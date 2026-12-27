"""
Systematic RAG evaluation and leak-free tuning script for ResearchMate.

Workflow (strictly avoiding data leakage):
1. Load verified evaluation dataset (`data/eval/eval_dataset.csv`) split into `dev` (30) and `test` (50).
2. Warm up embedding & cross-encoder models before any timed retrieval.
3. Tune ONLY the 3 base methods on the 30 `dev` questions (32 runs total, Top K = 5 fixed, overlap = 20%):
   - vector:     chunk_size [300, 500, 800, 1000] (4 runs)
   - bm25:       chunk_size [300, 500, 800, 1000] (4 runs)
   - hybrid_rrf: chunk_size [300, 500, 800, 1000] x cand_k [10, 20] x weights [(0.3,0.7), (0.5,0.5), (0.7,0.3)] (24 runs)
   Select each base method's winning config on `dev` (nDCG@5 -> Recall@5 -> lowest latency).
4. Do NOT tune reranked methods. Each reuses its base method's winning chunking and weights, returns 5 chunks:
   - vector_rerank: vector's chunk_size/overlap, retrieves & reranks 20 chunks -> top 5
   - bm25_rerank:   bm25's chunk_size/overlap, retrieves & reranks 20 chunks -> top 5
   - hybrid_rerank: hybrid_rrf's chunk_size/overlap, candidate_k, and weights; reranks at most top 20 fused -> top 5
5. Score the 3 reranked configs ONCE on `dev`.
6. For `results/best_config.json`, pick the lowest latency within 0.03 nDCG@5 of the best dev score among all 6.
   Save all 6 mode configs under `MODE_CONFIGS`.
7. ONLY THEN, evaluate the 6 fixed configs ONCE on the 50 held-out `test` questions.
8. Report test ranking AND base vs reranked deltas (nDCG@5, Recall@5, MRR, latency) with paired bootstrap 95% CI for nDCG@5.
9. NEVER index `data/papers` into the app's persistent ChromaDB store (all evaluation is strictly in-memory).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import CHARTS_DIR, EVAL_DIR, PAPERS_DIR, RESULTS_DIR, settings  # noqa: E402
from app.evaluator import compute_retrieval_metrics, evaluate_ragas, resolve_relevant_chunk_ids  # noqa: E402
from app.generation import LLMGenerator  # noqa: E402
from app.ingestion import DocumentStore  # noqa: E402
from app.retrieval import Retriever  # noqa: E402

FIXED_TOP_K = 5
RERANK_CANDIDATE_LIMIT = 20
CHUNK_SIZES = [300, 500, 800, 1000]
CANDIDATE_KS = [10, 20]
RRF_WEIGHT_PAIRS: List[Tuple[float, float]] = [(0.3, 0.7), (0.5, 0.5), (0.7, 0.3)]
BASE_METHODS = ["vector", "bm25", "hybrid_rrf"]
ALL_METHODS = ["vector", "bm25", "hybrid_rrf", "vector_rerank", "bm25_rerank", "hybrid_rerank"]
TOTAL_DEV_TUNING_RUNS = len(CHUNK_SIZES) * (1 + 1 + len(CANDIDATE_KS) * len(RRF_WEIGHT_PAIRS))  # 32


def load_eval_dataset(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found at {csv_path}. Run `python scripts/build_eval_dataset.py` first."
        )
    df = pd.read_csv(csv_path)
    df = df[df["verified"] == True].copy()  # noqa: E712
    if df.empty:
        raise ValueError("No verified rows found in eval_dataset.csv.")
    return df


def evaluate_retrieval_split(
    retriever: Retriever,
    split_df: pd.DataFrame,
    all_chunks: List[Dict[str, Any]],
    mode: str,
    vector_top_k: int,
    bm25_top_k: int,
    rerank_top_k: int = FIXED_TOP_K,
    rrf_weight_vector: float = 0.5,
    rrf_weight_bm25: float = 0.5,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Evaluate a retrieval configuration on a DataFrame split. Returns (summary, per_query_rows)."""
    per_query: List[Dict[str, float]] = []

    for _, row in split_df.iterrows():
        rel_pages = {p.strip() for p in str(row["relevant_pages"]).split(";") if p.strip()}
        relevant_ids = resolve_relevant_chunk_ids(
            all_chunks=all_chunks,
            relevant_pages=rel_pages,
            supporting_passage=str(row["supporting_passage"]),
        )
        if not relevant_ids:
            raise ValueError(
                f"No relevant chunk found for question: {row['question']!r} "
                f"(relevant_pages={sorted(rel_pages)})"
            )

        retrieved, latency_ms = retriever.retrieve(
            query=str(row["question"]),
            mode=mode,
            vector_top_k=vector_top_k,
            bm25_top_k=bm25_top_k,
            rerank_top_k=rerank_top_k,
            rrf_weight_vector=rrf_weight_vector,
            rrf_weight_bm25=rrf_weight_bm25,
        )
        retrieved_ids = [c["chunk_id"] for c in retrieved]
        m = compute_retrieval_metrics(retrieved_ids, relevant_ids, k=rerank_top_k)
        per_query.append({**m, "latency_ms": latency_ms})

    summary = {
        "recall_at_k": round(float(np.mean([m["recall_at_k"] for m in per_query])), 4),
        "precision_at_k": round(float(np.mean([m["precision_at_k"] for m in per_query])), 4),
        "mrr": round(float(np.mean([m["mrr"] for m in per_query])), 4),
        "ndcg_at_k": round(float(np.mean([m["ndcg_at_k"] for m in per_query])), 4),
        "avg_latency_ms": round(float(np.mean([m["latency_ms"] for m in per_query])), 2),
    }
    return summary, per_query


def paired_bootstrap_ci(
    base_scores: List[float],
    rerank_scores: List[float],
    n_resamples: int = 5000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean_delta, ci_low, ci_high) for paired bootstrap 95% CI of (rerank - base)."""
    diffs = np.array(rerank_scores, dtype=float) - np.array(base_scores, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_means = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = diffs[idx].mean()
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return round(float(diffs.mean()), 4), round(float(low), 4), round(float(high), 4)


def generate_charts(dev_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Create clean Matplotlib comparison charts in `results/charts/`."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("ggplot")

    # 1. Held-out Test Set retrieval methods comparison
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    metrics = ["recall_at_k", "precision_at_k", "mrr", "ndcg_at_k"]
    labels = ["Recall@5", "Precision@5", "MRR", "nDCG@5"]
    x = np.arange(len(labels))
    n_methods = max(1, len(test_df))
    width = 0.8 / n_methods

    for idx, (_, row) in enumerate(test_df.iterrows()):
        vals = [row[m] for m in metrics]
        ax.bar(x + idx * width, vals, width, label=row["mode"])

    ax.set_ylabel("Score")
    ax.set_title("Retrieval Method Comparison on Held-Out Test Set")
    ax.set_xticks(x + width * (n_methods - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=3, loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "retrieval_methods_comparison.png", dpi=150)
    plt.close()

    # 2. Dev Set Chunk Size Ablation (3 base methods tuned on dev)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    markers = {"vector": "o", "bm25": "s", "hybrid_rrf": "^"}
    for mode in BASE_METHODS:
        sub = (
            dev_df[dev_df["mode"] == mode]
            .groupby("chunk_size")["ndcg_at_k"]
            .max()
            .reset_index()
            .sort_values("chunk_size")
        )
        ax.plot(
            sub["chunk_size"],
            sub["ndcg_at_k"],
            marker=markers.get(mode, "o"),
            linewidth=2,
            label=mode,
        )
    ax.set_xlabel("Chunk Size (characters)")
    ax.set_ylabel("Best nDCG@5 (Dev)")
    ax.set_title("Chunk Size Ablation for Base Methods (Dev Set)")
    ax.set_xticks(CHUNK_SIZES)
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "chunk_size_ablation.png", dpi=150)
    plt.close()

    # 3. Latency vs nDCG@5 on Held-Out Test Set
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for _, row in test_df.iterrows():
        ax.scatter(row["avg_latency_ms"], row["ndcg_at_k"], s=140)
        ax.annotate(
            row["mode"],
            (row["avg_latency_ms"], row["ndcg_at_k"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
        )
    ax.set_xlabel("Average Retrieval Latency (ms)")
    ax.set_ylabel("nDCG@5")
    ax.set_title("Retrieval Quality vs. Latency Trade-off (Held-Out Test Set)")
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "latency_vs_ndcg.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ResearchMate leak-free evaluation.")
    parser.add_argument("--skip-ragas", action="store_true", help="Skip Groq/RAGAS generation evaluation.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_eval_dataset(EVAL_DIR / "eval_dataset.csv")
    dev_df = df[df["split"] == "dev"].copy()
    test_df = df[df["split"] == "test"].copy()
    print(f"Loaded verified eval dataset: {len(dev_df)} dev questions, {len(test_df)} test questions.")

    # Index each chunk size ONCE strictly in-memory (NEVER touches persistent user ChromaDB!)
    stores_by_size: Dict[int, Tuple[DocumentStore, Retriever, List[Dict[str, Any]]]] = {}
    warmed_up = False
    dev_tuning_rows: List[Dict[str, Any]] = []
    run_idx = 0

    for c_size in CHUNK_SIZES:
        c_overlap = int(c_size * 0.2)
        print(f"\n[Index] Building in-memory eval index for chunk_size={c_size}, overlap={c_overlap}...")
        exp_store = DocumentStore(persist_dir=None, collection_name=f"exp_grid_{c_size}")
        exp_store.reset_collection()
        exp_store.ingest_directory(PAPERS_DIR, chunk_size=c_size, chunk_overlap=c_overlap, overwrite=True)
        all_chunks = exp_store.get_all_chunks()
        exp_retriever = Retriever(store=exp_store)
        exp_retriever.refresh_bm25_index()
        stores_by_size[c_size] = (exp_store, exp_retriever, all_chunks)

        if not warmed_up:
            _ = exp_store.embedder
            _ = exp_retriever.reranker
            exp_retriever.retrieve("warm-up query for model initialization", mode="hybrid_rerank", rerank_top_k=FIXED_TOP_K)
            warmed_up = True
            print("Models loaded and warm-up search completed.")

        # 1) vector (4 runs)
        run_idx += 1
        res, _ = evaluate_retrieval_split(exp_retriever, dev_df, all_chunks, mode="vector", vector_top_k=FIXED_TOP_K, bm25_top_k=FIXED_TOP_K, rerank_top_k=FIXED_TOP_K)
        dev_tuning_rows.append({"run": run_idx, "mode": "vector", "chunk_size": c_size, "chunk_overlap": c_overlap, "candidate_k": FIXED_TOP_K, "w_vector": None, "w_bm25": None, "top_k": FIXED_TOP_K, **res})
        print(f"  [{run_idx}/{TOTAL_DEV_TUNING_RUNS}] vector (cs={c_size}) -> nDCG@5={res['ndcg_at_k']:.4f}, Recall@5={res['recall_at_k']:.4f}, Latency={res['avg_latency_ms']}ms")

        # 2) bm25 (4 runs)
        run_idx += 1
        res, _ = evaluate_retrieval_split(exp_retriever, dev_df, all_chunks, mode="bm25", vector_top_k=FIXED_TOP_K, bm25_top_k=FIXED_TOP_K, rerank_top_k=FIXED_TOP_K)
        dev_tuning_rows.append({"run": run_idx, "mode": "bm25", "chunk_size": c_size, "chunk_overlap": c_overlap, "candidate_k": FIXED_TOP_K, "w_vector": None, "w_bm25": None, "top_k": FIXED_TOP_K, **res})
        print(f"  [{run_idx}/{TOTAL_DEV_TUNING_RUNS}] bm25 (cs={c_size}) -> nDCG@5={res['ndcg_at_k']:.4f}, Recall@5={res['recall_at_k']:.4f}, Latency={res['avg_latency_ms']}ms")

        # 3) hybrid_rrf (24 runs)
        for cand_k in CANDIDATE_KS:
            for w_vec, w_bm25 in RRF_WEIGHT_PAIRS:
                run_idx += 1
                res, _ = evaluate_retrieval_split(
                    exp_retriever, dev_df, all_chunks,
                    mode="hybrid_rrf", vector_top_k=cand_k, bm25_top_k=cand_k,
                    rerank_top_k=FIXED_TOP_K, rrf_weight_vector=w_vec, rrf_weight_bm25=w_bm25,
                )
                dev_tuning_rows.append({"run": run_idx, "mode": "hybrid_rrf", "chunk_size": c_size, "chunk_overlap": c_overlap, "candidate_k": cand_k, "w_vector": w_vec, "w_bm25": w_bm25, "top_k": FIXED_TOP_K, **res})
                print(f"  [{run_idx}/{TOTAL_DEV_TUNING_RUNS}] hybrid_rrf (cs={c_size}, ck={cand_k}, w=({w_vec},{w_bm25})) -> nDCG@5={res['ndcg_at_k']:.4f}, Recall@5={res['recall_at_k']:.4f}, Latency={res['avg_latency_ms']}ms")

    dev_tuning_df = pd.DataFrame(dev_tuning_rows)
    dev_tuning_df.to_csv(RESULTS_DIR / "retrieval_grid_dev.csv", index=False)
    print(f"\n=== Base-Method Dev Grid Complete ({len(dev_tuning_df)} runs saved to results/retrieval_grid_dev.csv) ===")

    # Select winning config for each of the 3 base methods strictly on DEV
    mode_configs: Dict[str, Dict[str, Any]] = {}
    dev_all_rows: List[Dict[str, Any]] = []

    print("\n=== Best Dev Settings Selected Per Base Method ===")
    for mode in BASE_METHODS:
        sub = dev_tuning_df[dev_tuning_df["mode"] == mode]
        best = sub.sort_values(
            by=["ndcg_at_k", "recall_at_k", "avg_latency_ms"],
            ascending=[False, False, True],
        ).iloc[0]
        c_size = int(best["chunk_size"])
        c_overlap = int(best["chunk_overlap"])
        cand_k = int(best["candidate_k"])
        w_vec = 0.5 if pd.isna(best["w_vector"]) else float(best["w_vector"])
        w_bm25 = 0.5 if pd.isna(best["w_bm25"]) else float(best["w_bm25"])

        cfg = {
            "mode": mode,
            "chunk_size": c_size,
            "chunk_overlap": c_overlap,
            "candidate_k": cand_k,
            "w_vector": None if pd.isna(best["w_vector"]) else w_vec,
            "w_bm25": None if pd.isna(best["w_bm25"]) else w_bm25,
            "top_k": FIXED_TOP_K,
        }
        mode_configs[mode] = cfg
        dev_all_rows.append(
            {
                **cfg,
                "recall_at_k": float(best["recall_at_k"]),
                "precision_at_k": float(best["precision_at_k"]),
                "mrr": float(best["mrr"]),
                "ndcg_at_k": float(best["ndcg_at_k"]),
                "avg_latency_ms": float(best["avg_latency_ms"]),
            }
        )
        print(
            f"  {mode:14s} | chunk_size={c_size}, cand_k={cand_k}, w=({cfg['w_vector']}, {cfg['w_bm25']}) -> "
            f"Dev nDCG@5={best['ndcg_at_k']:.4f}, Recall@5={best['recall_at_k']:.4f}, Latency={best['avg_latency_ms']}ms"
        )

    # Derive the 3 reranked configs directly from their base winners (NO tuning of reranked methods)
    rerank_specs = [
        ("vector_rerank", "vector", RERANK_CANDIDATE_LIMIT),
        ("bm25_rerank", "bm25", RERANK_CANDIDATE_LIMIT),
        ("hybrid_rerank", "hybrid_rrf", mode_configs["hybrid_rrf"]["candidate_k"]),
    ]

    print("\n=== Scoring Fixed Reranked Configs ONCE on Dev ===")
    for rr_mode, base_mode, cand_k in rerank_specs:
        base_cfg = mode_configs[base_mode]
        c_size = int(base_cfg["chunk_size"])
        c_overlap = int(base_cfg["chunk_overlap"])
        w_vec = 0.5 if base_cfg["w_vector"] is None else float(base_cfg["w_vector"])
        w_bm25 = 0.5 if base_cfg["w_bm25"] is None else float(base_cfg["w_bm25"])

        _, exp_retriever, all_chunks = stores_by_size[c_size]
        res, _ = evaluate_retrieval_split(
            retriever=exp_retriever,
            split_df=dev_df,
            all_chunks=all_chunks,
            mode=rr_mode,
            vector_top_k=cand_k,
            bm25_top_k=cand_k,
            rerank_top_k=FIXED_TOP_K,
            rrf_weight_vector=w_vec,
            rrf_weight_bm25=w_bm25,
        )
        cfg = {
            "mode": rr_mode,
            "chunk_size": c_size,
            "chunk_overlap": c_overlap,
            "candidate_k": cand_k,
            "w_vector": base_cfg["w_vector"],
            "w_bm25": base_cfg["w_bm25"],
            "top_k": FIXED_TOP_K,
        }
        mode_configs[rr_mode] = cfg
        dev_all_rows.append({**cfg, **res})
        print(
            f"  {rr_mode:14s} | chunk_size={c_size}, cand_k={cand_k}, w=({cfg['w_vector']}, {cfg['w_bm25']}) -> "
            f"Dev nDCG@5={res['ndcg_at_k']:.4f}, Recall@5={res['recall_at_k']:.4f}, Latency={res['avg_latency_ms']}ms"
        )

    dev_all_df = pd.DataFrame(dev_all_rows)
    dev_all_df.to_csv(RESULTS_DIR / "retrieval_comparison_dev.csv", index=False)

    # Choose app default STRICTLY from DEV across all 6:
    # lowest latency within 0.03 nDCG@5 of the top dev nDCG@5
    top_dev_ndcg = float(dev_all_df["ndcg_at_k"].max())
    near_best = dev_all_df[dev_all_df["ndcg_at_k"] >= top_dev_ndcg - 0.03]
    default_row = near_best.sort_values(
        by=["avg_latency_ms", "ndcg_at_k"],
        ascending=[True, False],
    ).iloc[0]

    def_mode = str(default_row["mode"])
    def_cfg = mode_configs[def_mode]
    best_cfg = {
        "CHUNK_SIZE": int(def_cfg["chunk_size"]),
        "CHUNK_OVERLAP": int(def_cfg["chunk_overlap"]),
        "VECTOR_TOP_K": int(def_cfg["candidate_k"]),
        "BM25_TOP_K": int(def_cfg["candidate_k"]),
        "RERANK_TOP_K": FIXED_TOP_K,
        "RRF_WEIGHT_VECTOR": 0.5 if def_cfg["w_vector"] is None else float(def_cfg["w_vector"]),
        "RRF_WEIGHT_BM25": 0.5 if def_cfg["w_bm25"] is None else float(def_cfg["w_bm25"]),
        "DEFAULT_RETRIEVAL_MODE": def_mode,
        "SELECTED_FROM": "dev",
        "MODE_CONFIGS": {
            m: {
                "chunk_size": int(c["chunk_size"]),
                "chunk_overlap": int(c["chunk_overlap"]),
                "vector_top_k": int(c["candidate_k"]),
                "bm25_top_k": int(c["candidate_k"]),
                "rerank_top_k": FIXED_TOP_K,
                "rrf_weight_vector": 0.5 if c["w_vector"] is None else float(c["w_vector"]),
                "rrf_weight_bm25": 0.5 if c["w_bm25"] is None else float(c["w_bm25"]),
            }
            for m, c in mode_configs.items()
        },
    }
    best_cfg_path = RESULTS_DIR / "best_config.json"
    existing_override = {}
    if best_cfg_path.exists():
        try:
            old_data = json.loads(best_cfg_path.read_text(encoding="utf-8"))
            if old_data.get("MANUAL_DEFAULT_OVERRIDE"):
                existing_override = old_data
        except Exception:
            existing_override = {}

    if existing_override:
        print(
            f"\n[best_config.json] Preserving existing MANUAL_DEFAULT_OVERRIDE default: "
            f"{existing_override.get('DEFAULT_RETRIEVAL_MODE')} (not overwriting)."
        )
    else:
        best_cfg_path.write_text(json.dumps(best_cfg, indent=2), encoding="utf-8")
        print(
            f"\n[best_config.json] App default selected STRICTLY from DEV "
            f"(within 0.03 nDCG@5 of {top_dev_ndcg:.4f}, lowest latency): {def_mode} "
            f"(chunk_size={def_cfg['chunk_size']}, cand_k={def_cfg['candidate_k']}, "
            f"dev_ndcg={default_row['ndcg_at_k']:.4f}, dev_latency={default_row['avg_latency_ms']}ms)"
        )

    # Evaluate the 6 fixed configs ONCE on held-out TEST split
    test_rows: List[Dict[str, Any]] = []
    per_query_test: Dict[str, List[Dict[str, float]]] = {}

    for mode in ALL_METHODS:
        cfg = mode_configs[mode]
        c_size = int(cfg["chunk_size"])
        cand_k = int(cfg["candidate_k"])
        w_vec = 0.5 if cfg["w_vector"] is None else float(cfg["w_vector"])
        w_bm25 = 0.5 if cfg["w_bm25"] is None else float(cfg["w_bm25"])

        _, exp_retriever, all_chunks = stores_by_size[c_size]
        res, pq = evaluate_retrieval_split(
            retriever=exp_retriever,
            split_df=test_df,
            all_chunks=all_chunks,
            mode=mode,
            vector_top_k=cand_k,
            bm25_top_k=cand_k,
            rerank_top_k=FIXED_TOP_K,
            rrf_weight_vector=w_vec,
            rrf_weight_bm25=w_bm25,
        )
        per_query_test[mode] = pq
        test_rows.append({**cfg, **res})

    test_results_df = pd.DataFrame(test_rows).sort_values(
        by=["ndcg_at_k", "recall_at_k", "avg_latency_ms"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    test_results_df.insert(0, "rank", range(1, len(test_results_df) + 1))
    test_results_df.to_csv(RESULTS_DIR / "retrieval_comparison_test.csv", index=False)

    print("\n=== Held-Out Test Set Ranking (Best to Least) ===")
    print(test_results_df.to_string(index=False))

    # Base vs Reranked deltas + paired bootstrap 95% CI for nDCG@5
    by_mode = test_results_df.set_index("mode")
    delta_rows: List[Dict[str, Any]] = []
    pairs = [
        ("vector", "vector_rerank"),
        ("bm25", "bm25_rerank"),
        ("hybrid_rrf", "hybrid_rerank"),
    ]
    for base_m, rr_m in pairs:
        b = by_mode.loc[base_m]
        r = by_mode.loc[rr_m]
        base_ndcgs = [x["ndcg_at_k"] for x in per_query_test[base_m]]
        rr_ndcgs = [x["ndcg_at_k"] for x in per_query_test[rr_m]]
        mean_d, ci_lo, ci_hi = paired_bootstrap_ci(base_ndcgs, rr_ndcgs)
        delta_rows.append(
            {
                "base": base_m,
                "reranked": rr_m,
                "delta_ndcg_at_5": round(float(r["ndcg_at_k"] - b["ndcg_at_k"]), 4),
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "delta_recall_at_5": round(float(r["recall_at_k"] - b["recall_at_k"]), 4),
                "delta_mrr": round(float(r["mrr"] - b["mrr"]), 4),
                "delta_latency_ms": round(float(r["avg_latency_ms"] - b["avg_latency_ms"]), 2),
            }
        )

    deltas_df = pd.DataFrame(delta_rows)
    deltas_df.to_csv(RESULTS_DIR / "base_vs_reranked_test.csv", index=False)
    print("\n=== Base vs. Reranked Deltas (Held-Out Test Set, Paired Bootstrap 95% CI for nDCG@5) ===")
    print(deltas_df.to_string(index=False))

    generate_charts(dev_tuning_df, test_results_df)
    print(f"\nSaved charts to {CHARTS_DIR}")
    print("Note: data/papers was evaluated strictly in-memory; persistent user ChromaDB was NOT modified.")

    # Optional RAGAS Generation Evaluation
    has_groq = bool(settings.GROQ_API_KEY and settings.GROQ_API_KEY != "your_groq_api_key_here")
    if args.skip_ragas or not has_groq:
        print("\nSkipping RAGAS generation evaluation (set GROQ_API_KEY in .env and omit --skip-ragas to run).")
        return

    print("\n[RAGAS Eval] Comparing vector vs hybrid_rerank on held-out test set...")
    generator = LLMGenerator()
    ragas_rows = []
    for mode in ["vector", "hybrid_rerank"]:
        cfg = mode_configs[mode]
        c_size = int(cfg["chunk_size"])
        cand_k = int(cfg["candidate_k"])
        _, exp_retriever, _ = stores_by_size[c_size]

        samples = []
        gen_latencies = []
        tokens = []
        for _, row in test_df.iterrows():
            chunks, _ = exp_retriever.retrieve(
                query=str(row["question"]),
                mode=mode,
                vector_top_k=cand_k,
                bm25_top_k=cand_k,
                rerank_top_k=FIXED_TOP_K,
            )
            gen = generator.generate_answer(str(row["question"]), chunks)
            samples.append(
                {
                    "question": str(row["question"]),
                    "answer": gen["answer"],
                    "contexts": [c["text"] for c in chunks],
                    "ground_truth": str(row["reference_answer"]),
                }
            )
            gen_latencies.append(gen["latency_ms"])
            tokens.append(gen["total_tokens"])

        ragas_scores = evaluate_ragas(
            samples=samples,
            groq_api_key=settings.GROQ_API_KEY,
            groq_model=settings.GROQ_MODEL,
            embedding_model_name=settings.EMBEDDING_MODEL,
        )
        ragas_rows.append(
            {
                "mode": mode,
                "chunk_size": c_size,
                "candidate_k": cand_k,
                "faithfulness": round(ragas_scores["faithfulness"], 4),
                "answer_relevancy": round(ragas_scores["answer_relevancy"], 4),
                "avg_gen_latency_ms": round(float(np.mean(gen_latencies)), 2),
                "avg_total_tokens": round(float(np.mean(tokens)), 1),
            }
        )

    ragas_df = pd.DataFrame(ragas_rows)
    ragas_df.to_csv(RESULTS_DIR / "ragas_eval_test.csv", index=False)
    print("\n=== Held-Out Test Set RAGAS Evaluation ===")
    print(ragas_df.to_string(index=False))


if __name__ == "__main__":
    main()

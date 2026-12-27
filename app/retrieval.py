"""
Retrieval and reranking module for ResearchMate.
Implements 6 independently testable retrieval modes:
1. vector         (Vector similarity search)
2. bm25           (BM25 keyword search)
3. hybrid_rrf     (Vector + BM25 via Reciprocal Rank Fusion)
4. vector_rerank  (Vector + Cross-Encoder reranking)
5. bm25_rerank    (BM25 + Cross-Encoder reranking)
6. hybrid_rerank  (Hybrid RRF + Cross-Encoder reranking)
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.config import settings
from app.ingestion import DocumentStore


def tokenize(text: str) -> List[str]:
    """Simple, deterministic lowercase alphanumeric tokenizer for BM25."""
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    """Supports Vector, BM25, Hybrid (RRF), and Cross-Encoder Reranking variants."""

    def __init__(
        self,
        store: DocumentStore,
        reranker_model_name: str = settings.RERANKER_MODEL,
    ) -> None:
        self.store = store
        self.reranker_model_name = reranker_model_name
        self._reranker: Optional[CrossEncoder] = None

        # Cached BM25 index state
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_chunks: List[Dict[str, Any]] = []

    @property
    def reranker(self) -> CrossEncoder:
        """Lazy-load the local Hugging Face Cross-Encoder reranking model."""
        if self._reranker is None:
            self._reranker = CrossEncoder(self.reranker_model_name)
        return self._reranker

    def refresh_bm25_index(self) -> None:
        """Rebuild the in-memory BM25 index from all chunks currently in ChromaDB."""
        chunks = self.store.get_all_chunks()
        self._bm25_chunks = chunks
        if chunks:
            tokenized_corpus = [tokenize(c["text"]) for c in chunks]
            self._bm25 = BM25Okapi(tokenized_corpus)
        else:
            self._bm25 = None

    def _ensure_bm25(self) -> None:
        """Ensure BM25 index is initialized and matches the store count."""
        store_count = self.store.collection.count()
        if self._bm25 is None or len(self._bm25_chunks) != store_count:
            self.refresh_bm25_index()

    def vector_search(
        self,
        query: str,
        top_k: int = settings.VECTOR_TOP_K,
        doc_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k chunks using dense vector cosine similarity."""
        total = self.store.collection.count()
        if total == 0:
            return []

        where_filter = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        k = min(top_k, total)
        query_emb = self.store.embedder.encode([query], normalize_embeddings=True).tolist()
        res = self.store.collection.query(
            query_embeddings=query_emb,
            n_results=k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        distances = res.get("distances", [[]])[0]

        results: List[Dict[str, Any]] = []
        for cid, text, meta, dist in zip(ids, docs, metas, distances):
            similarity = float(1.0 - dist)
            results.append(
                {
                    "chunk_id": cid,
                    "text": text,
                    "metadata": meta,
                    "score": round(similarity, 6),
                    "retrieval_method": "vector",
                }
            )
        return results

    def bm25_search(
        self,
        query: str,
        top_k: int = settings.BM25_TOP_K,
        doc_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k chunks using BM25 lexical keyword matching."""
        self._ensure_bm25()
        if not self._bm25 or not self._bm25_chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        allowed = set(doc_ids) if doc_ids else None

        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results: List[Dict[str, Any]] = []
        for idx in ranked_indices:
            chunk = self._bm25_chunks[idx]
            if allowed is not None and chunk["metadata"].get("doc_id") not in allowed:
                continue
            results.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "score": round(float(scores[idx]), 6),
                    "retrieval_method": "bm25",
                }
            )
            if len(results) >= top_k:
                break
        return results

    def hybrid_rrf_search(
        self,
        query: str,
        vector_top_k: int = settings.VECTOR_TOP_K,
        bm25_top_k: int = settings.BM25_TOP_K,
        rrf_weight_vector: float = settings.RRF_WEIGHT_VECTOR,
        rrf_weight_bm25: float = settings.RRF_WEIGHT_BM25,
        rrf_k: int = settings.RRF_K,
        top_k: Optional[int] = None,
        doc_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Combine Vector and BM25 rankings using weighted Reciprocal Rank Fusion (RRF):
            RRF_score(d) = w_vec / (rrf_k + rank_vec(d)) + w_bm25 / (rrf_k + rank_bm25(d))
        """
        vec_results = self.vector_search(query, top_k=vector_top_k, doc_ids=doc_ids)
        bm25_results = self.bm25_search(query, top_k=bm25_top_k, doc_ids=doc_ids)

        fused: Dict[str, Dict[str, Any]] = {}
        rrf_scores: Dict[str, float] = {}

        for rank, item in enumerate(vec_results, start=1):
            cid = item["chunk_id"]
            fused[cid] = item
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (rrf_weight_vector / (rrf_k + rank))

        for rank, item in enumerate(bm25_results, start=1):
            cid = item["chunk_id"]
            if cid not in fused:
                fused[cid] = item
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (rrf_weight_bm25 / (rrf_k + rank))

        sorted_cids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)
        if top_k is not None:
            sorted_cids = sorted_cids[:top_k]

        results: List[Dict[str, Any]] = []
        for cid in sorted_cids:
            entry = dict(fused[cid])
            entry["score"] = round(float(rrf_scores[cid]), 6)
            entry["retrieval_method"] = "hybrid_rrf"
            results.append(entry)
        return results

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = settings.RERANK_TOP_K,
        method_label: str = "hybrid_rerank",
    ) -> List[Dict[str, Any]]:
        """Reorder retrieved candidate chunks using a Hugging Face Cross-Encoder."""
        if not candidates:
            return []

        pairs = [(query, c["text"]) for c in candidates]
        scores = self.reranker.predict(pairs)

        scored = []
        for cand, score in zip(candidates, scores):
            entry = dict(cand)
            entry["score"] = round(float(score), 6)
            entry["retrieval_method"] = method_label
            scored.append(entry)

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def retrieve(
        self,
        query: str,
        mode: str = settings.DEFAULT_RETRIEVAL_MODE,
        vector_top_k: int = settings.VECTOR_TOP_K,
        bm25_top_k: int = settings.BM25_TOP_K,
        rerank_top_k: int = settings.RERANK_TOP_K,
        rrf_weight_vector: float = settings.RRF_WEIGHT_VECTOR,
        rrf_weight_bm25: float = settings.RRF_WEIGHT_BM25,
        rrf_k: int = settings.RRF_K,
        doc_ids: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """
        Unified retrieval entry point supporting:
        - "vector", "bm25", "hybrid_rrf"
        - "vector_rerank", "bm25_rerank", "hybrid_rerank"
        Returns (chunks, latency_ms).
        """
        start = time.perf_counter()

        if mode == "vector":
            results = self.vector_search(query, top_k=rerank_top_k, doc_ids=doc_ids)
        elif mode == "bm25":
            results = self.bm25_search(query, top_k=rerank_top_k, doc_ids=doc_ids)
        elif mode == "hybrid_rrf":
            results = self.hybrid_rrf_search(
                query,
                vector_top_k=vector_top_k,
                bm25_top_k=bm25_top_k,
                rrf_weight_vector=rrf_weight_vector,
                rrf_weight_bm25=rrf_weight_bm25,
                rrf_k=rrf_k,
                top_k=rerank_top_k,
                doc_ids=doc_ids,
            )
        elif mode == "vector_rerank":
            candidates = self.vector_search(query, top_k=min(20, max(vector_top_k, 20)), doc_ids=doc_ids)
            results = self.rerank(query, candidates, top_k=rerank_top_k, method_label="vector_rerank")
        elif mode == "bm25_rerank":
            candidates = self.bm25_search(query, top_k=min(20, max(bm25_top_k, 20)), doc_ids=doc_ids)
            results = self.rerank(query, candidates, top_k=rerank_top_k, method_label="bm25_rerank")
        elif mode == "hybrid_rerank":
            candidates = self.hybrid_rrf_search(
                query,
                vector_top_k=vector_top_k,
                bm25_top_k=bm25_top_k,
                rrf_weight_vector=rrf_weight_vector,
                rrf_weight_bm25=rrf_weight_bm25,
                rrf_k=rrf_k,
                top_k=20,
                doc_ids=doc_ids,
            )
            results = self.rerank(query, candidates, top_k=rerank_top_k, method_label="hybrid_rerank")
        else:
            raise ValueError(
                f"Unknown retrieval mode '{mode}'. Choose from: "
                "vector, bm25, hybrid_rrf, vector_rerank, bm25_rerank, hybrid_rerank."
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return results, latency_ms

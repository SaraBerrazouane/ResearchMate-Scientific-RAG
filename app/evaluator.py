"""
Evaluation module for ResearchMate.
Computes standard IR retrieval metrics (Recall@K, Precision@K, MRR, nDCG@K)
and optional RAGAS generation metrics (Faithfulness, Answer Relevancy) using
Groq + local Hugging Face embeddings (zero OpenAI dependency).
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Set

import numpy as np


def recall_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def precision_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / len(top_k)


def reciprocal_rank(retrieved_ids: List[str], relevant_ids: Set[str]) -> float:
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    dcg = 0.0
    for idx, cid in enumerate(top_k, start=1):
        if cid in relevant_ids:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def _normalize_words(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def resolve_relevant_chunk_ids(
    all_chunks: List[Dict[str, Any]],
    relevant_pages: Set[str],
    supporting_passage: str,
) -> Set[str]:
    """
    Match a verified `supporting_passage` and `relevant_pages` (e.g., {'1706.03762:3'})
    against the actual chunks produced for a given chunk_size/overlap.
    """
    passage_clean = re.sub(r"\s+", " ", supporting_passage).strip().lower()
    passage_words = _normalize_words(passage_clean)
    matched: Set[str] = set()

    for chunk in all_chunks:
        meta = chunk["metadata"]
        page_key = f"{meta['doc_id']}:{meta['page_number']}"
        if page_key not in relevant_pages:
            continue

        chunk_clean = re.sub(r"\s+", " ", chunk["text"]).strip().lower()
        # Exact substring match (either direction) or strong word-overlap ratio
        if passage_clean[:80] in chunk_clean or chunk_clean[:80] in passage_clean:
            matched.add(chunk["chunk_id"])
            continue

        chunk_words = _normalize_words(chunk_clean)
        if passage_words and chunk_words:
            overlap = len(passage_words & chunk_words) / min(len(passage_words), len(chunk_words))
            if overlap >= 0.6:
                matched.add(chunk["chunk_id"])

    return matched


def compute_retrieval_metrics(
    retrieved_ids: List[str],
    relevant_ids: Set[str],
    k: int,
) -> Dict[str, float]:
    """Compute Recall@K, Precision@K, MRR, and nDCG@K for a single query."""
    return {
        "recall_at_k": recall_at_k(retrieved_ids, relevant_ids, k),
        "precision_at_k": precision_at_k(retrieved_ids, relevant_ids, k),
        "mrr": reciprocal_rank(retrieved_ids, relevant_ids),
        "ndcg_at_k": ndcg_at_k(retrieved_ids, relevant_ids, k),
    }


def evaluate_ragas(
    samples: List[Dict[str, Any]],
    groq_api_key: str,
    groq_model: str,
    embedding_model_name: str,
) -> Dict[str, float]:
    """
    Run RAGAS Faithfulness and Answer Relevancy using Groq + local HuggingFace embeddings.
    `samples` is a list of dicts with keys: question, answer, contexts, ground_truth.
    """
    from datasets import Dataset
    from langchain_groq import ChatGroq
    from sentence_transformers import SentenceTransformer
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, faithfulness
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import BaseRagasEmbeddings

    class LocalSentenceTransformerEmbeddings(BaseRagasEmbeddings):
        def __init__(self, model_name: str) -> None:
            self.model = SentenceTransformer(model_name)

        def embed_query(self, text: str) -> List[float]:
            return self.model.encode(text, normalize_embeddings=True).tolist()

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            return self.model.encode(texts, normalize_embeddings=True).tolist()

        async def aembed_query(self, text: str) -> List[float]:
            return self.embed_query(text)

        async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
            return self.embed_documents(texts)

    llm = LangchainLLMWrapper(
        ChatGroq(api_key=groq_api_key, model=groq_model, temperature=0.0)
    )
    embeddings = LocalSentenceTransformerEmbeddings(embedding_model_name)

    dataset = Dataset.from_list(samples)
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False,
    )
    df = result.to_pandas()
    return {
        "faithfulness": float(np.nanmean(df["faithfulness"])) if "faithfulness" in df else 0.0,
        "answer_relevancy": float(np.nanmean(df["answer_relevancy"])) if "answer_relevancy" in df else 0.0,
    }


async def evaluate_single_ragas(
    question: str,
    answer: str,
    contexts: List[str],
    groq_api_key: str,
    groq_model: str,
    embedding_model_name: str,
    ground_truth: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluate a single Q/A/context turn using RAGAS + Groq (`strictness=1` for Answer Relevance).
    Computes exactly 4 standard metrics:
      - Faithfulness (no reference required)
      - Answer Relevance (no reference required)
      - Context Precision (requires ground-truth reference)
      - Context Recall (requires ground-truth reference)
    Never returns 0 for a missing or failed metric.
    """
    if not groq_api_key or groq_api_key == "your_groq_api_key_here":
        raise RuntimeError("GROQ_API_KEY is not configured in .env.")

    from langchain_groq import ChatGroq
    from sentence_transformers import SentenceTransformer
    from ragas.dataset_schema import SingleTurnSample
    from ragas.embeddings import BaseRagasEmbeddings
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerRelevancy,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
    )

    class LocalSentenceTransformerEmbeddings(BaseRagasEmbeddings):
        def __init__(self, model_name: str) -> None:
            self.model = SentenceTransformer(model_name)

        def embed_query(self, text: str) -> List[float]:
            return self.model.encode(text, normalize_embeddings=True).tolist()

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            return self.model.encode(texts, normalize_embeddings=True).tolist()

        async def aembed_query(self, text: str) -> List[float]:
            return self.embed_query(text)

        async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
            return self.embed_documents(texts)

    llm = LangchainLLMWrapper(ChatGroq(api_key=groq_api_key, model=groq_model, temperature=0.0, max_tokens=4096))
    embeddings = LocalSentenceTransformerEmbeddings(embedding_model_name)
    gt = (ground_truth or "").strip()

    sample_kwargs: Dict[str, Any] = {
        "user_input": question,
        "response": answer,
        "retrieved_contexts": contexts,
    }
    if gt:
        sample_kwargs["reference"] = gt
    sample = SingleTurnSample(**sample_kwargs)

    async def _run_metric(metric_obj: Any) -> Dict[str, Any]:
        try:
            score = await metric_obj.single_turn_ascore(sample)
            if score is None or (isinstance(score, float) and math.isnan(score)):
                return {"score": None, "error": "Metric returned no valid score."}
            return {"score": round(float(score), 4), "error": None}
        except Exception as exc:
            msg = str(exc)
            if "rate" in msg.lower() or "429" in msg:
                msg = "Rate limit reached on Groq API. Wait a moment and try again."
            return {"score": None, "error": msg[:220]}

    results: Dict[str, Any] = {
        "faithfulness": {
            "label": "Faithfulness",
            "description": "Checks the generated answer against the retrieved chunks.",
            **(await _run_metric(Faithfulness(llm=llm))),
        },
        "answer_relevancy": {
            "label": "Answer Relevance",
            "description": "Checks the generated answer against the original question.",
            **(await _run_metric(AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=1))),
        },
    }

    if gt:
        results["context_precision"] = {
            "label": "Context Precision",
            "description": "Checks retrieved chunks against the reference answer.",
            **(await _run_metric(LLMContextPrecisionWithReference(llm=llm))),
        }
        results["context_recall"] = {
            "label": "Context Recall",
            "description": "Checks whether retrieved chunks cover the information in the reference answer.",
            **(await _run_metric(LLMContextRecall(llm=llm))),
        }
    else:
        placeholder = "Enter the true answer and we will evaluate this score."
        results["context_precision"] = {
            "label": "Context Precision",
            "description": "Checks retrieved chunks against the reference answer.",
            "score": None,
            "error": None,
            "message": placeholder,
        }
        results["context_recall"] = {
            "label": "Context Recall",
            "description": "Checks whether retrieved chunks cover the information in the reference answer.",
            "score": None,
            "error": None,
            "message": placeholder,
        }

    return {
        "estimate_label": "LLM-judged estimates",
        "model": groq_model,
        "has_ground_truth": bool(gt),
        "metrics": results,
    }

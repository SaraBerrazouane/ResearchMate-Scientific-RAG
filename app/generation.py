"""
LLM generation module for ResearchMate.
Uses Groq API by default (configured via .env) and enforces strict,
evidence-grounded sentence-level citations with abstention support.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional

from groq import Groq

from app.config import settings

ABSTENTION_TEXT = (
    "I do not have sufficient evidence in the uploaded papers to answer this question."
)

SYSTEM_PROMPT = """You are ResearchMate, a rigorous scientific research assistant.
You must answer the user's question using ONLY the numbered source passages provided below.

Formatting & Style Rules:
1. Write a clear, well-structured, easy-to-scan answer. Use short paragraphs or clean bullet points (`- `) when presenting multiple points, comparisons, or steps.
2. **Bold** important terms, method names, key findings, and core concepts using `**term**` so the reader can scan the answer effortlessly.
3. Every single sentence AND every single bullet point MUST end with one or more numbered citations corresponding to the provided passages, e.g., `[1]` or `[1][2]`. Never leave any sentence or bullet without a citation.

Evidence Rules:
4. Do NOT use any outside knowledge, assumptions, or unverified claims.
5. Do NOT invent citation numbers. Only cite numbers that appear in the provided passages.
6. If the provided passages do not contain enough evidence to answer the question, respond ONLY with:
   "I do not have sufficient evidence in the uploaded papers to answer this question." """


def find_uncited_sentences(answer_text: str, max_citation_idx: int) -> List[str]:
    """
    Flag any factual sentence or bullet point in the answer that does not contain
    a valid `[n]` citation (1 <= n <= max_citation_idx).
    """
    if not answer_text or ABSTENTION_TEXT.lower() in answer_text.lower():
        return []

    cite_re = re.compile(r"\[(\d+)\]")
    uncited: List[str] = []

    for raw_line in answer_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Strip leading markdown bullet marker
        is_bullet = line.startswith("- ") or line.startswith("* ")
        if is_bullet:
            line = line[2:].strip()
            if line and not any(1 <= int(n) <= max_citation_idx for n in cite_re.findall(line)):
                uncited.append(line)
            continue

        # Split paragraph line into sentences while keeping short abbreviations intact
        parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9*\"'(])", line) if s.strip()]
        for sent in parts:
            # Skip tiny label lines like "Key findings:"
            if sent.endswith(":") and len(sent) < 60:
                continue
            if len(sent) < 12:
                continue
            nums = [int(n) for n in cite_re.findall(sent)]
            if not any(1 <= n <= max_citation_idx for n in nums):
                uncited.append(sent)

    return uncited


class LLMGenerator:
    """Configurable LLM answer generator with Groq support and citation mapping."""

    def __init__(
        self,
        provider: str = settings.LLM_PROVIDER,
        api_key: str = settings.GROQ_API_KEY,
        model: str = settings.GROQ_MODEL,
        temperature: float = settings.LLM_TEMPERATURE,
        max_tokens: int = settings.LLM_MAX_TOKENS,
    ) -> None:
        self.provider = provider.lower()
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._groq_client: Optional[Groq] = None

    def _get_groq_client(self) -> Groq:
        if not self.api_key or self.api_key == "your_groq_api_key_here":
            raise RuntimeError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your free Groq API key "
                "from https://console.groq.com/keys."
            )
        if self._groq_client is None:
            self._groq_client = Groq(api_key=self.api_key)
        return self._groq_client

    def _build_context(self, chunks: List[Dict[str, Any]]) -> str:
        blocks = []
        for idx, chunk in enumerate(chunks, start=1):
            meta = chunk["metadata"]
            blocks.append(
                f"[{idx}] Paper: {meta.get('paper_title', 'Unknown')} | "
                f"Page: {meta.get('page_number', '?')} | "
                f"File: {meta.get('source_filename', '')}\n"
                f"{chunk['text']}"
            )
        return "\n\n---\n\n".join(blocks)

    def _call_llm(self, user_prompt: str) -> Dict[str, Any]:
        if self.provider != "groq":
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{self.provider}'. Currently supported: 'groq'."
            )

        client = self._get_groq_client()
        response = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = (response.choices[0].message.content or "").strip()
        usage = getattr(response, "usage", None)
        return {
            "content": content,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(usage, "total_tokens", 0) or 0,
        }

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Generate a citation-grounded answer from retrieved chunks.
        Returns answer text, structured citation metadata, token counts, and latency.
        """
        if not retrieved_chunks:
            return {
                "answer": ABSTENTION_TEXT,
                "citations": [],
                "abstained": True,
                "latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "model": self.model,
            }

        context_str = self._build_context(retrieved_chunks)
        user_prompt = (
            f"Question: {question}\n\n"
            f"Retrieved Passages:\n{context_str}\n\n"
            "Write a well-structured answer with numbered citations [1], [2], etc. at the end of every factual sentence."
        )

        start = time.perf_counter()
        llm_out = self._call_llm(user_prompt)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        answer_text = llm_out["content"]
        abstained = ABSTENTION_TEXT.lower() in answer_text.lower()

        # Find all valid [n] citations referenced in the answer
        max_idx = len(retrieved_chunks)
        cited_numbers = sorted(
            {
                int(num)
                for num in re.findall(r"\[(\d+)\]", answer_text)
                if 1 <= int(num) <= max_idx
            }
        )
        uncited_sentences = [] if abstained else find_uncited_sentences(answer_text, max_idx)

        # Build structured citation list for every retrieved chunk (marking which were cited)
        citations = []
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            meta = chunk["metadata"]
            citations.append(
                {
                    "citation_number": idx,
                    "cited_in_answer": idx in cited_numbers,
                    "doc_id": meta.get("doc_id", ""),
                    "paper_title": meta.get("paper_title", "Unknown"),
                    "page_number": int(meta.get("page_number", 1)),
                    "chunk_id": chunk["chunk_id"],
                    "source_filename": meta.get("source_filename", ""),
                    "excerpt": chunk["text"],
                    "score": chunk.get("score", 0.0),
                }
            )

        return {
            "answer": answer_text,
            "citations": citations,
            "abstained": abstained,
            "uncited_sentences": uncited_sentences,
            "latency_ms": latency_ms,
            "prompt_tokens": llm_out["prompt_tokens"],
            "completion_tokens": llm_out["completion_tokens"],
            "total_tokens": llm_out["total_tokens"],
            "model": self.model,
        }

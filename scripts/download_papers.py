"""
Downloads 10 foundational AI/RAG research papers from arXiv using the official arXiv API.
Saves PDFs to `data/papers/` and writes a metadata manifest `data/papers/manifest.json`.
"""

from __future__ import annotations

import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

import requests

# Allow running from repo root: python scripts/download_papers.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import PAPERS_DIR  # noqa: E402

ARXIV_IDS: List[str] = [
    "1706.03762",  # Attention Is All You Need
    "2005.11401",  # Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
    "2004.04906",  # Dense Passage Retrieval (DPR)
    "2106.09685",  # LoRA: Low-Rank Adaptation of Large Language Models
    "1810.04805",  # BERT
    "2210.03629",  # ReAct
    "2312.10997",  # RAG for LLMs: A Survey
    "2201.11990",  # Chain-of-Thought Prompting
    "2005.14165",  # Language Models are Few-Shot Learners (GPT-3)
    "2305.14314",  # QLoRA
]

HEADERS = {
    "User-Agent": "ResearchMate/1.0 (Educational RAG Portfolio Project; mailto:researchmate@example.com)"
}


def fetch_arxiv_metadata(arxiv_ids: List[str]) -> List[Dict[str, str]]:
    """Query the official arXiv Atom API for paper titles, summaries, and PDF links."""
    id_list = ",".join(arxiv_ids)
    url = f"https://export.arxiv.org/api/query?id_list={id_list}&max_results={len(arxiv_ids)}"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(resp.text)

    papers: List[Dict[str, str]] = []
    for entry in root.findall("atom:entry", ns):
        raw_id = entry.findtext("atom:id", default="", namespaces=ns)
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1].split("v")[0]
        title = " ".join(entry.findtext("atom:title", default="", namespaces=ns).split())
        published = entry.findtext("atom:published", default="", namespaces=ns)[:10]

        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        for link in entry.findall("atom:link", ns):
            if link.attrib.get("title") == "pdf":
                pdf_url = link.attrib.get("href", pdf_url)
                break

        papers.append(
            {
                "doc_id": arxiv_id,
                "title": title,
                "published": published,
                "pdf_url": pdf_url,
            }
        )
    return papers


def download_papers() -> None:
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Querying arXiv API for {len(ARXIV_IDS)} papers...")
    papers = fetch_arxiv_metadata(ARXIV_IDS)

    manifest = []
    for idx, paper in enumerate(papers, start=1):
        doc_id = paper["doc_id"]
        dest = PAPERS_DIR / f"{doc_id}.pdf"

        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"[{idx}/{len(papers)}] Already exists: {dest.name} ({paper['title'][:60]}...)")
        else:
            print(f"[{idx}/{len(papers)}] Downloading {doc_id}: {paper['title'][:60]}...")
            resp = requests.get(paper["pdf_url"], headers=HEADERS, timeout=60)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            # Polite delay between arXiv PDF downloads
            time.sleep(1.5)

        manifest.append({**paper, "filename": dest.name, "size_bytes": dest.stat().st_size})

    manifest_path = PAPERS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDone! Saved {len(manifest)} PDFs to {PAPERS_DIR}")


if __name__ == "__main__":
    download_papers()

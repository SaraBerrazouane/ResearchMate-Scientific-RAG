"""
Document ingestion pipeline for ResearchMate:
PDF upload -> PyMuPDF text extraction -> cleaning -> chunking -> Hugging Face embedding -> ChromaDB storage.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import pymupdf as fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from app.config import CHROMA_DIR, PAPERS_DIR, settings


def clean_text(text: str) -> str:
    """Clean extracted PDF text while preserving sentence structure."""
    if not text:
        return ""
    # Rejoin words broken across lines with hyphens (e.g., "trans-\nformer" -> "transformer")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    # Replace remaining single newlines inside paragraphs with spaces
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    # Collapse multiple blank lines and extra spaces
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    # Remove non-printable control characters except newlines
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text.strip()


def _is_valid_title_line(line: str) -> bool:
    """Reject page numbers, very short lines, arXiv headers, and punctuation-only lines."""
    s = line.strip()
    if len(s) < 8:
        return False
    if s.lower().startswith("arxiv:"):
        return False
    # Reject bare numbers, "Page 1", "1 / 10", etc.
    if re.fullmatch(r"[\d\s/\-–—.]+", s) or re.fullmatch(r"page\s+\d+(\s+of\s+\d+)?", s, re.I):
        return False
    alpha_count = sum(1 for ch in s if ch.isalpha())
    return alpha_count >= 5


def infer_paper_title(doc: fitz.Document, fallback_name: str) -> str:
    """Extract paper title from PDF metadata or first page text."""
    meta_title = re.sub(r"\s+", " ", (doc.metadata or {}).get("title", "")).strip()
    # Ignore generic or placeholder PDF metadata titles
    if _is_valid_title_line(meta_title) and meta_title.lower() not in {"untitled", "arxiv", "document"}:
        return meta_title

    if len(doc) > 0:
        for line in doc[0].get_text("text").splitlines():
            clean_line = re.sub(r"\s+", " ", line).strip()
            if _is_valid_title_line(clean_line):
                return clean_line[:180]

    return fallback_name


def extract_pages_from_pdf(pdf_path: Path) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Extract cleaned text page-by-page from a PDF using PyMuPDF.
    Returns (paper_title, pages) where each page has 1-indexed `page_number` and `text`.
    """
    doc = fitz.open(str(pdf_path))
    try:
        paper_title = infer_paper_title(doc, pdf_path.stem)
        pages: List[Dict[str, Any]] = []
        for idx in range(len(doc)):
            raw_text = doc[idx].get_text("text")
            cleaned = clean_text(raw_text)
            if cleaned:
                pages.append(
                    {
                        "page_number": idx + 1,  # 1-indexed for user-facing citations
                        "text": cleaned,
                    }
                )
        return paper_title, pages
    finally:
        doc.close()


def chunk_pages(
    doc_id: str,
    paper_title: str,
    source_filename: str,
    pages: List[Dict[str, Any]],
    chunk_size: int = settings.CHUNK_SIZE,
    chunk_overlap: int = settings.CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Split each page's text into overlapping chunks while preserving page-level metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[Dict[str, Any]] = []
    for page in pages:
        page_num = page["page_number"]
        page_chunks = splitter.split_text(page["text"])
        for c_idx, chunk_text in enumerate(page_chunks):
            chunk_text = re.sub(r"^(?:\.\s+)+", "", chunk_text.strip()).strip()
            if not chunk_text:
                continue
            chunk_id = f"{doc_id}_p{page_num}_c{c_idx}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "doc_id": doc_id,
                        "paper_title": paper_title,
                        "page_number": page_num,
                        "chunk_id": chunk_id,
                        "source_filename": source_filename,
                    },
                }
            )
    return chunks


class DocumentStore:
    """Manages local Hugging Face embeddings and persistent ChromaDB storage."""

    def __init__(
        self,
        persist_dir: Optional[Path] = CHROMA_DIR,
        collection_name: str = "research_mate_chunks",
        embedding_model_name: str = settings.EMBEDDING_MODEL,
    ) -> None:
        self.persist_dir = Path(persist_dir) if persist_dir is not None else None
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name

        if self.persist_dir is not None:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        else:
            # In-memory Chroma client (ideal for temporary grid-search experiments on Windows)
            self.client = chromadb.EphemeralClient()

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder: Optional[SentenceTransformer] = None

    @property
    def embedder(self) -> SentenceTransformer:
        """Lazy-load the Hugging Face embedding model locally."""
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def reset_collection(self) -> None:
        """Delete and recreate the ChromaDB collection (used for experiments or full re-indexing)."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def ingest_pdf(
        self,
        pdf_path: Path,
        doc_id: Optional[str] = None,
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP,
        overwrite: bool = True,
    ) -> Dict[str, Any]:
        """
        Run full ingestion pipeline for a single PDF and store chunks in ChromaDB.
        Returns summary metadata about the ingested document.
        """
        pdf_path = Path(pdf_path)
        doc_id = doc_id or pdf_path.stem

        if overwrite:
            self.delete_document(doc_id)

        paper_title, pages = extract_pages_from_pdf(pdf_path)
        chunks = chunk_pages(
            doc_id=doc_id,
            paper_title=paper_title,
            source_filename=pdf_path.name,
            pages=pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        if not chunks:
            return {
                "doc_id": doc_id,
                "paper_title": paper_title,
                "source_filename": pdf_path.name,
                "num_pages": len(pages),
                "num_chunks": 0,
            }

        texts = [c["text"] for c in chunks]
        ids = [c["chunk_id"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        embeddings = self.embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True).tolist()

        # Batch upsert to stay well within ChromaDB batch limits
        batch_size = 256
        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            self.collection.add(
                ids=ids[start:end],
                documents=texts[start:end],
                metadatas=metadatas[start:end],
                embeddings=embeddings[start:end],
            )

        return {
            "doc_id": doc_id,
            "paper_title": paper_title,
            "source_filename": pdf_path.name,
            "num_pages": len(pages),
            "num_chunks": len(chunks),
        }

    def ingest_directory(
        self,
        papers_dir: Path = PAPERS_DIR,
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP,
        overwrite: bool = True,
    ) -> List[Dict[str, Any]]:
        """Ingest all PDF files in a directory."""
        pdf_files = sorted(Path(papers_dir).glob("*.pdf"))
        results = []
        for pdf_file in pdf_files:
            results.append(
                self.ingest_pdf(
                    pdf_path=pdf_file,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    overwrite=overwrite,
                )
            )
        return results

    def delete_document(self, doc_id: str) -> None:
        """Remove all chunks belonging to `doc_id` from ChromaDB."""
        existing = self.collection.get(where={"doc_id": doc_id})
        if existing and existing.get("ids"):
            self.collection.delete(ids=existing["ids"])

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """Return all stored chunks with their text and metadata."""
        data = self.collection.get(include=["documents", "metadatas"])
        ids = data.get("ids", []) or []
        docs = data.get("documents", []) or []
        metas = data.get("metadatas", []) or []
        return [
            {"chunk_id": cid, "text": text, "metadata": meta}
            for cid, text, meta in zip(ids, docs, metas)
        ]

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return a summary list of all indexed papers."""
        chunks = self.get_all_chunks()
        papers: Dict[str, Dict[str, Any]] = {}
        for chunk in chunks:
            meta = chunk["metadata"]
            doc_id = meta["doc_id"]
            if doc_id not in papers:
                papers[doc_id] = {
                    "doc_id": doc_id,
                    "paper_title": meta.get("paper_title", doc_id),
                    "source_filename": meta.get("source_filename", f"{doc_id}.pdf"),
                    "pages": set(),
                    "num_chunks": 0,
                }
            papers[doc_id]["pages"].add(int(meta.get("page_number", 1)))
            papers[doc_id]["num_chunks"] += 1

        summary = []
        for info in papers.values():
            summary.append(
                {
                    "doc_id": info["doc_id"],
                    "paper_title": info["paper_title"],
                    "source_filename": info["source_filename"],
                    "num_pages": len(info["pages"]),
                    "num_chunks": info["num_chunks"],
                }
            )
        return sorted(summary, key=lambda x: x["paper_title"].lower())

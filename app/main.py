"""
FastAPI backend for ResearchMate.
Serves the web UI and provides endpoints for PDF upload, library management,
hybrid RAG question answering, and highlighted PDF page rendering.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import shutil
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List, Optional

import pymupdf as fitz
from fastapi import Cookie, Depends, FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import STATIC_DIR, USER_PAPERS_DIR, settings
from app.evaluator import evaluate_single_ragas
from app.generation import LLMGenerator
from app.ingestion import DocumentStore
from app.retrieval import Retriever

# Refuse to start on Render if DEMO_PASSWORD is missing
if settings.IS_RENDER and not settings.DEMO_PASSWORD:
    raise RuntimeError("DEMO_PASSWORD must be set when running on Render.")

_SESSION_SECRET = (settings.SESSION_SECRET or settings.DEMO_PASSWORD or secrets.token_hex(32)).encode("utf-8")
_SESSION_COOKIE = "rm_session"

# Simple in-memory rolling 1-hour rate limiters (per session)
_ask_timestamps: Dict[str, Deque[float]] = defaultdict(deque)
_eval_timestamps: Dict[str, Deque[float]] = defaultdict(deque)


def _sign_session(session_id: str) -> str:
    sig = hmac.new(_SESSION_SECRET, session_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{session_id}.{sig}"


def _verify_session_cookie(cookie_val: Optional[str]) -> Optional[str]:
    if not cookie_val or "." not in cookie_val:
        return None
    session_id, sig = cookie_val.rsplit(".", 1)
    if not session_id or not re.fullmatch(r"[a-f0-9]{16,64}", session_id):
        return None
    expected = hmac.new(_SESSION_SECRET, session_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return session_id if hmac.compare_digest(sig, expected) else None


def require_session(rm_session: Optional[str] = Cookie(default=None, alias=_SESSION_COOKIE)) -> str:
    """Require a valid signed DEMO_PASSWORD session cookie on every protected API route."""
    sid = _verify_session_cookie(rm_session)
    if not sid:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in.")
    return sid


def _check_rate_limit(store_map: Dict[str, Deque[float]], key: str, limit: int, label: str) -> None:
    now = time.time()
    window = 3600.0
    dq = store_map[key]
    while dq and now - dq[0] > window:
        dq.popleft()
    if len(dq) >= limit:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit reached: max {limit} {label} per hour. Please try again later.",
        )
    dq.append(now)


def _session_prefix(session_id: str) -> str:
    return f"{session_id}__"


def _session_dir(session_id: str) -> Path:
    d = USER_PAPERS_DIR / session_id
    d.mkdir(parents=True, exist_ok=True)
    return d

app = FastAPI(
    title="ResearchMate API",
    description="Evaluated Research-Paper RAG Application with Hybrid Retrieval, Reranking & Grounded Citations",
    version="1.0.0",
)

# Initialize shared core components
store = DocumentStore()
retriever = Retriever(store=store)
generator = LLMGenerator()

# Serve static frontend assets
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, description="User question across selected papers")
    doc_ids: Optional[List[str]] = Field(default=None, description="Selected paper doc_ids to search")
    retrieval_mode: str = Field(default=settings.DEFAULT_RETRIEVAL_MODE)
    vector_top_k: Optional[int] = Field(default=None, ge=1, le=50)
    bm25_top_k: Optional[int] = Field(default=None, ge=1, le=50)
    rerank_top_k: Optional[int] = Field(default=None, ge=1, le=20)
    rrf_weight_vector: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    rrf_weight_bm25: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class LoginRequest(BaseModel):
    password: str = Field(..., min_length=1)


class EvaluateRequest(BaseModel):
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    contexts: List[str] = Field(..., min_length=1)
    ground_truth: Optional[str] = Field(default=None)


def _find_pdf_path(doc_id: str, session_id: str) -> Path:
    """Locate a user-uploaded PDF file belonging to `session_id`."""
    prefix = _session_prefix(session_id)
    if not doc_id.startswith(prefix):
        raise HTTPException(status_code=404, detail="PDF not found.")
    stem = doc_id[len(prefix):]
    sdir = _session_dir(session_id)
    direct = sdir / f"{stem}.pdf"
    if direct.exists():
        return direct
    for p in sdir.glob("*.pdf"):
        if p.stem == stem:
            return p
    raise HTTPException(status_code=404, detail=f"PDF for document '{stem}' not found.")


def _highlight_excerpt_on_page(page: fitz.Page, excerpt: str) -> int:
    """
    Highlight the WHOLE retrieved chunk on a PyMuPDF page, handling line breaks,
    hyphenation, and two-column layouts.
    """
    if not excerpt or not excerpt.strip():
        return 0

    clean = re.sub(r"(\w)-\s+(\w)", r"\1\2", re.sub(r"\s+", " ", excerpt)).strip()
    flags = fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_DEHYPHENATE
    rects: List[fitz.Rect] = []

    # Primary strategy: match every sentence across the ENTIRE chunk
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(s.strip()) >= 8]
    if not sentences:
        sentences = [clean]

    for sent in sentences:
        found = page.search_for(sent, flags=flags)
        if found:
            rects.extend(found)
            continue

        # Fallback for line breaks / two-column splits / hyphenation: sliding 5-word windows over the FULL sentence
        words = sent.split()
        if len(words) <= 5:
            rects.extend(page.search_for(sent, flags=flags))
            continue
        for i in range(0, len(words) - 3, 4):
            phrase = " ".join(words[i : i + 5])
            if len(phrase) >= 12:
                rects.extend(page.search_for(phrase, flags=flags))

    # Deduplicate overlapping rects so highlights stay clean and even
    unique_rects: List[fitz.Rect] = []
    for r in rects:
        if any(abs(r.x0 - u.x0) < 1 and abs(r.y0 - u.y0) < 1 and abs(r.x1 - u.x1) < 1 and abs(r.y1 - u.y1) < 1 for u in unique_rects):
            continue
        unique_rects.append(r)

    for rect in unique_rects:
        annot = page.add_highlight_annot(rect)
        annot.set_colors(stroke=(1.0, 0.92, 0.25))  # Highlighter yellow
        annot.update()

    return len(unique_rects)


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(status_code=204)


@app.post("/api/login")
async def login(payload: LoginRequest, response: Response) -> dict:
    if not settings.DEMO_PASSWORD:
        raise HTTPException(
            status_code=503,
            detail="DEMO_PASSWORD is not configured on the server.",
        )
    if not hmac.compare_digest(payload.password, settings.DEMO_PASSWORD):
        raise HTTPException(status_code=401, detail="Incorrect password.")
    session_id = secrets.token_hex(16)
    response.set_cookie(
        key=_SESSION_COOKIE,
        value=_sign_session(session_id),
        httponly=True,
        samesite="lax",
        secure=settings.IS_RENDER,
        max_age=60 * 60 * 24,
    )
    return {"ok": True}


@app.post("/api/logout")
async def logout(response: Response) -> dict:
    response.delete_cookie(key=_SESSION_COOKIE)
    return {"ok": True}


@app.get("/api/health")
async def health_check(rm_session: Optional[str] = Cookie(default=None, alias=_SESSION_COOKIE)) -> dict:
    authed = _verify_session_cookie(rm_session) is not None
    return {
        "status": "ok",
        "auth_required": True,
        "authenticated": authed,
        "default_retrieval_mode": settings.DEFAULT_RETRIEVAL_MODE,
    }


def _list_session_papers(session_id: str) -> List[dict]:
    prefix = _session_prefix(session_id)
    return [d for d in store.list_documents() if d["doc_id"].startswith(prefix)]


@app.get("/api/papers")
async def list_papers(session_id: str = Depends(require_session)) -> dict:
    return {"papers": _list_session_papers(session_id)}


@app.post("/api/papers/upload")
async def upload_papers(
    files: List[UploadFile] = File(...),
    session_id: str = Depends(require_session),
) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    prefix = _session_prefix(session_id)
    sdir = _session_dir(session_id)
    uploaded = []
    for file in files:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"Only PDF files are supported (got '{file.filename}').")

        safe_name = Path(file.filename).name
        dest_path = sdir / safe_name
        with dest_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        summary = store.ingest_pdf(dest_path, doc_id=f"{prefix}{dest_path.stem}", overwrite=True)
        uploaded.append(summary)

    retriever.refresh_bm25_index()
    return {"uploaded": uploaded, "papers": _list_session_papers(session_id)}


@app.delete("/api/papers/{doc_id}")
async def delete_paper(doc_id: str, session_id: str = Depends(require_session)) -> dict:
    prefix = _session_prefix(session_id)
    if not doc_id.startswith(prefix):
        raise HTTPException(status_code=404, detail="PDF not found.")
    stem = doc_id[len(prefix):]
    store.delete_document(doc_id)
    pdf_path = _session_dir(session_id) / f"{stem}.pdf"
    if pdf_path.exists():
        pdf_path.unlink()
    retriever.refresh_bm25_index()
    return {"deleted": doc_id, "papers": _list_session_papers(session_id)}


@app.post("/api/ask")
async def ask_question(payload: AskRequest, session_id: str = Depends(require_session)) -> dict:
    _check_rate_limit(_ask_timestamps, session_id, settings.RATE_LIMIT_ASK_PER_HOUR, "questions")

    session_papers = _list_session_papers(session_id)
    if not session_papers:
        raise HTTPException(
            status_code=400,
            detail="No research papers are indexed in your library yet. Please upload at least one PDF first.",
        )

    allowed_ids = {p["doc_id"] for p in session_papers}
    if payload.doc_ids is not None:
        selected = [d for d in payload.doc_ids if d in allowed_ids]
        if not selected:
            raise HTTPException(
                status_code=400,
                detail="Please select at least one paper in your library.",
            )
    else:
        selected = list(allowed_ids)

    mode_cfg = (settings.MODE_CONFIGS or {}).get(payload.retrieval_mode, {})
    vec_k = payload.vector_top_k if payload.vector_top_k is not None else mode_cfg.get("vector_top_k", settings.VECTOR_TOP_K)
    bm25_k = payload.bm25_top_k if payload.bm25_top_k is not None else mode_cfg.get("bm25_top_k", settings.BM25_TOP_K)
    rr_k = payload.rerank_top_k if payload.rerank_top_k is not None else mode_cfg.get("rerank_top_k", settings.RERANK_TOP_K)
    w_vec = payload.rrf_weight_vector if payload.rrf_weight_vector is not None else mode_cfg.get("rrf_weight_vector", settings.RRF_WEIGHT_VECTOR)
    w_bm25 = payload.rrf_weight_bm25 if payload.rrf_weight_bm25 is not None else mode_cfg.get("rrf_weight_bm25", settings.RRF_WEIGHT_BM25)

    try:
        chunks, retrieval_ms = retriever.retrieve(
            query=payload.question,
            mode=payload.retrieval_mode,
            vector_top_k=vec_k,
            bm25_top_k=bm25_k,
            rerank_top_k=rr_k,
            rrf_weight_vector=w_vec,
            rrf_weight_bm25=w_bm25,
            doc_ids=selected,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        gen_result = generator.generate_answer(question=payload.question, retrieved_chunks=chunks)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {exc}") from exc

    return {
        "question": payload.question,
        "retrieval_mode": payload.retrieval_mode,
        "retrieval_latency_ms": retrieval_ms,
        "generation_latency_ms": gen_result["latency_ms"],
        "answer": gen_result["answer"],
        "abstained": gen_result["abstained"],
        "uncited_sentences": gen_result.get("uncited_sentences", []),
        "citations": gen_result["citations"],
        "prompt_tokens": gen_result["prompt_tokens"],
        "completion_tokens": gen_result["completion_tokens"],
        "total_tokens": gen_result["total_tokens"],
        "model": gen_result["model"],
    }


@app.post("/api/evaluate")
async def evaluate_answer(payload: EvaluateRequest, session_id: str = Depends(require_session)) -> dict:
    _check_rate_limit(_eval_timestamps, session_id, settings.RATE_LIMIT_EVAL_PER_HOUR, "evaluations")
    try:
        return await evaluate_single_ragas(
            question=payload.question,
            answer=payload.answer,
            contexts=payload.contexts,
            groq_api_key=settings.GROQ_API_KEY,
            groq_model=settings.GROQ_MODEL,
            embedding_model_name=settings.EMBEDDING_MODEL,
            ground_truth=payload.ground_truth,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAGAS evaluation failed: {exc}") from exc


@app.get("/api/papers/{doc_id}/pdf")
async def get_raw_pdf(doc_id: str, session_id: str = Depends(require_session)) -> FileResponse:
    pdf_path = _find_pdf_path(doc_id, session_id)
    return FileResponse(str(pdf_path), media_type="application/pdf", filename=pdf_path.name)


@app.get("/api/papers/{doc_id}/page/{page_number}")
async def render_pdf_page(
    doc_id: str,
    page_number: int,
    highlight: Optional[str] = Query(default=None, description="Supporting passage to highlight"),
    session_id: str = Depends(require_session),
) -> Response:
    pdf_path = _find_pdf_path(doc_id, session_id)
    doc = fitz.open(str(pdf_path))
    try:
        total_pages = len(doc)
        if page_number < 1 or page_number > total_pages:
            raise HTTPException(
                status_code=404,
                detail=f"Page {page_number} out of range (1..{total_pages}).",
            )
        page = doc[page_number - 1]
        hits = 0
        if highlight:
            hits = _highlight_excerpt_on_page(page, highlight)

        pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
        png_bytes = pix.tobytes("png")
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Total-Pages": str(total_pages),
                "X-Highlight-Hits": str(hits),
            },
        )
    finally:
        doc.close()

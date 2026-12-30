# ResearchMate

**Ask questions about research papers and check every answer in the original PDF.**

![A citation opens the PDF with the passage highlighted](docs/citation-highlight.png)
*A citation opens the PDF with the passage highlighted*

## What it does

- Upload and manage PDF papers
- Get answers with numbered citations
- Click a citation to open the page with the passage highlighted
- Choose keyword (BM25) or semantic search, with optional reranking
- Evaluate answers with RAGAS

## Screenshots

![Answer with numbered citations](docs/cited-answer.png)
*Answer with numbered citations*

![RAGAS scores for an answer](docs/ragas-scores.png)
*RAGAS scores for an answer*

## How it works

```mermaid
flowchart LR
    A[PDF] --> B[Chunks + page numbers] --> C[BM25 or vector search] --> D[Optional reranking] --> E[LLM] --> F[Cited answer]
```

## Results

Tested on 50 questions (plus 30 used for tuning) over 10 AI papers.

| Method | nDCG@5 | Recall@5 | MRR | Latency |
|---|---:|---:|---:|---:|
| **BM25** | **0.651** | **0.78** | 0.646 | **8 ms** |
| BM25 + reranking | 0.633 | 0.69 | 0.647 | 1.5 s |
| Hybrid + reranking | 0.633 | 0.69 | 0.647 | 1.5 s |
| Vector + reranking | 0.632 | 0.75 | 0.612 | 1.3 s |
| Hybrid (RRF) | 0.611 | 0.72 | 0.617 | 30 ms |
| Vector | 0.505 | 0.65 | 0.468 | 20 ms |

**What I learned**

- The simplest method won on this data.
- Reranking clearly helped vector search (+0.127 nDCG@5, 95% CI 0.038–0.217), but not BM25 or hybrid.

**Limits:** small dataset, questions often reuse the papers’ wording (good for BM25), and the experiment design was revised after early test runs, so scores may be optimistic.

## Tech stack

Python · FastAPI · ChromaDB · PyMuPDF · `all-MiniLM-L6-v2` · `ms-marco-MiniLM-L-6-v2` · Groq (`gpt-oss-20b`) · RAGAS

## Run it

```bash
git clone https://github.com/SaraBerrazouane/research-mate.git
cd research-mate
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

In `.env`, set `GROQ_API_KEY`, `DEMO_PASSWORD` and `SESSION_SECRET`. Then:

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. To reproduce the benchmark:

```bash
python scripts/download_papers.py
python scripts/run_experiments.py --skip-ragas
```

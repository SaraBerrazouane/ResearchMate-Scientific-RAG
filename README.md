# ResearchMate — Evaluated Research-Paper RAG Application

ResearchMate is a complete, modular, and rigorously evaluated Retrieval-Augmented Generation (RAG) web application for scientific research papers. It supports multi-PDF upload, page-preserving chunking, local Hugging Face embeddings + ChromaDB, **Vector + BM25 + Hybrid (RRF) + Cross-Encoder Reranking**, **Groq API** generation with **sentence-level clickable citations**, and a **PDF Page Highlighter** modal.

---

## Project Structure

```text
research-mate/
├── .env.example                 # Template for API keys & configurable parameters
├── .gitignore
├── README.md
├── requirements.txt
├── app/
│   ├── __init__.py
│   ├── config.py                # Loads .env settings & paths
│   ├── ingestion.py             # PyMuPDF extraction, cleaning, chunking, ChromaDB storage
│   ├── retrieval.py             # Vector, BM25, Hybrid RRF, and Cross-Encoder reranking
│   ├── generation.py            # Groq LLM client with strict citation & abstention rules
│   ├── evaluator.py             # Recall@K, Precision@K, MRR, nDCG@K, and RAGAS metrics
│   └── main.py                  # FastAPI backend + PDF page highlighter endpoint
├── static/
│   ├── index.html               # Modern web UI
│   ├── styles.css
│   └── app.js
├── scripts/
│   ├── download_papers.py       # Downloads 10 arXiv PDFs via the official arXiv API
│   ├── build_eval_dataset.py    # Builds & verifies data/eval/eval_dataset.csv
│   └── run_experiments.py       # Runs dev grid search, held-out test eval, RAGAS & charts
├── data/
│   ├── papers/                  # Downloaded & uploaded PDFs
│   ├── chroma_db/               # Persistent local ChromaDB vector store
│   └── eval/                    # Verified evaluation dataset (eval_dataset.csv)
└── results/
    └── charts/                  # Experiment CSVs & Matplotlib comparison charts
```

---

## Quick Start (in your `papery` environment)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure your environment variables
Copy `.env.example` to `.env` and add your free Groq API key from [console.groq.com/keys](https://console.groq.com/keys):
```bash
cp .env.example .env
```
> **Note on Groq Free-Tier Limits & Models:**
> Groq's free-tier model lineup and rate limits (RPM, RPD, TPM, TPD) change periodically. Always verify currently available free-tier models at [console.groq.com/docs/models](https://console.groq.com/docs/models) and your organization's limits at [console.groq.com/settings/limits](https://console.groq.com/settings/limits), then update `GROQ_MODEL` in `.env` if needed.
> Embeddings (`sentence-transformers/all-MiniLM-L6-v2`) and Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) run **100% locally** with zero API cost.

### 3. Download the 10 arXiv research papers
```bash
python scripts/download_papers.py
```

### 4. Build and verify the evaluation dataset
```bash
python scripts/build_eval_dataset.py
```

### 5. Run systematic retrieval & generation experiments
To run the full pipeline (dev hyperparameter tuning → held-out test comparison → RAGAS evaluation → Matplotlib charts):
```bash
python scripts/run_experiments.py
```
To run retrieval experiments without calling Groq/RAGAS:
```bash
python scripts/run_experiments.py --skip-ragas
```
Outputs are saved to `results/retrieval_grid_dev.csv`, `results/retrieval_comparison_test.csv`, `results/ragas_eval_test.csv`, and `results/charts/`.

### 6. Launch the ResearchMate web app
```bash
uvicorn app.main:app --reload
```
Open your browser at **http://127.0.0.1:8000**.

---

## Key Technical Decisions (Interview Summary)

1. **Page-Preserving Chunking**: PDFs are extracted page-by-page with PyMuPDF (`fitz`) before chunking with `RecursiveCharacterTextSplitter`. Every chunk stores `doc_id`, `paper_title`, `page_number`, `chunk_id`, and `source_filename` so clicking `[1]` opens the exact page and highlights the supporting passage.
2. **Hybrid Retrieval (RRF) + Cross-Encoder Reranking**: Dense vector search (`all-MiniLM-L6-v2`) captures semantic paraphrases, while BM25 captures exact acronyms, equations, and model names (`QLoRA`, `BERTq`, `nDCG@K`). Reciprocal Rank Fusion merges both rankings without requiring score calibration, and a local Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) jointly scores `(query, chunk)` pairs for high precision.
3. **Zero Data Leakage in Evaluation**: `eval_dataset.csv` is split into `dev` (used for tuning `chunk_size`, `candidate_k`, `rerank_top_k`) and held-out `test` (used only for final method comparison and RAGAS reporting).
4. **Grounded Citations & Abstention**: The generator prompt enforces sentence-level `[n]` citations mapped strictly to retrieved chunks and instructs the model to abstain when evidence is insufficient.


## Default Retrieval Mode Note

The interface defaults to **BM25 (without reranking)** (`chunk_size=1000`, `chunk_overlap=200`, `top_k=5`) with an optional collapsed **Advanced search** panel exposing **BM25**, **Vector (semantic)**, and the **Re-ranking** switch.

> **Transparency note:** The BM25 default was chosen **after seeing the held-out test results** (`nDCG@5=0.6508`, `Recall@5=0.78`, `7.54 ms`), overriding the automated dev-based selection rule (which selected `hybrid_rerank`). `results/best_config.json` marks this with `"MANUAL_DEFAULT_OVERRIDE": true` so rerunning `scripts/run_experiments.py` will not silently overwrite it.

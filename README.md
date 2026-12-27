# ResearchMate

Ask questions about research papers and get answers with citations you can check in the PDF.

## Features

- Upload your own PDFs and manage them in **My Library**
- Answers with numbered citations; click one to see the passage highlighted on its page
- **BM25** (keyword) or **semantic** (vector) search, with optional reranking
- On-demand answer evaluation with **RAGAS**

## Which search should I use?

It depends on your question, so both are available:

- **BM25** works better when you use the exact terms from the paper, such as method names, acronyms or numbers.
- **Semantic search** works better when you ask in your own words.

Hybrid search is not in the app. With reranking it gave the same results as BM25, and without reranking it scored lower, so it did not justify the extra complexity. Its code is kept for comparison.

## How it works

1. PDFs are split into chunks, keeping their page numbers.
2. The most relevant chunks are retrieved for your question.
3. An LLM answers from those 5 chunks and cites them.

## Tech stack

| Part | Technology |
| --- | --- |
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| PDF processing | PyMuPDF, LangChain text splitters |
| Search | ChromaDB, `all-MiniLM-L6-v2`, BM25 |
| Reranking | `ms-marco-MiniLM-L-6-v2` cross-encoder |
| LLM | `openai/gpt-oss-20b` on Groq |
| Evaluation | RAGAS |

## Results

Benchmark: 80 questions on 10 AI papers (30 for tuning, 50 for testing). Scores below are on the 50 test questions.

| Method | nDCG@5 | Recall@5 | MRR | Latency |
| --- | ---: | ---: | ---: | ---: |
| **BM25** | **0.651** | **0.78** | **0.646** | 8 ms |
| BM25 + reranking | 0.633 | 0.69 | 0.647 | 1.5 s |
| Hybrid + reranking | 0.633 | 0.69 | 0.647 | 1.5 s |
| Vector + reranking | 0.632 | 0.75 | 0.612 | 1.3 s |
| Hybrid (RRF) | 0.611 | 0.72 | 0.617 | 30 ms |
| Vector | 0.505 | 0.65 | 0.468 | 20 ms |

**What I learned**

- Reranking clearly improved vector search (+0.127 nDCG@5, 95% CI 0.038 to 0.217).
- Reranking showed no reliable gain for BM25 or hybrid search.
- BM25 was a strong and much faster baseline than the reranked methods.
- Hybrid + reranking matched BM25 + reranking: with its BM25-heavy weights, the reranker received the same candidates.

**Method and limits**

- Hyperparameters were tuned on the tuning set. Reranked methods reuse the settings of their base method.
- The experiment design was also revised after earlier test runs, so these scores may be optimistic.
- The questions often reuse the papers' wording, which likely favors BM25.

## Run locally

```bash
git clone https://github.com/SaraBerrazouane/research-mate.git
cd research-mate
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Add your [Groq API key](https://console.groq.com/keys) to `.env`, then start the app:

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000.

## Reproduce the experiments

```bash
python scripts/download_papers.py
python scripts/run_experiments.py --skip-ragas
```

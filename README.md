# ResearchMate-Scientific-RAG

A research paper assistant that lets you ask questions about scientific PDFs and verify answers through citations linked to the original document.

Upload papers, search their content, and get answers grounded in retrieved passages. Each citation takes you to the relevant PDF page, with the supporting text highlighted.

## Features

- **PDF library:** Upload, browse, and manage research papers.
- **Source-grounded answers:** Answers include numbered citations linked to their source passages.
- **PDF navigation:** Open a cited passage on the correct page, with the relevant text highlighted.
- **Two retrieval methods:** Choose BM25 keyword search or semantic vector search.
- **Optional reranking:** Reorder retrieved passages using a cross-encoder.
- **Retrieval evaluation:** Compare search configurations using a benchmark dataset.
- **RAGAS evaluation:** Evaluate generated answers on demand.

## How it works

ResearchMate follows a standard Retrieval-Augmented Generation (RAG) pipeline.

### 1. Document indexing

When a PDF is uploaded, its text is extracted and divided into smaller chunks. Page information is preserved so that retrieved passages can be traced back to the original document.

Each chunk is embedded and stored in ChromaDB for semantic retrieval. The application also supports BM25 keyword retrieval.

```mermaid
flowchart TD
    A[Upload PDF] --> B[Extract text with PyMuPDF]
    B --> C[Split text into chunks]
    C --> D[Preserve page metadata]
    D --> E[Generate embeddings]
    E --> F[(ChromaDB)]
    D --> G[BM25 index]
```

### 2. Question answering

When a user asks a question, they choose a retrieval method:

- **BM25:** Finds passages using keyword matching. Useful for exact terminology, acronyms, and specific names.
- **Semantic search:** Uses embeddings to find passages based on meaning, even when the question uses different wording.

An optional cross-encoder reranks retrieved candidates. The final five passages are provided to the LLM as context. The generated answer includes citations that connect back to the original PDF pages.

```mermaid
flowchart TD
    A[User question] --> B{Retrieval method}
    B -->|BM25| C[Keyword retrieval]
    B -->|Semantic| D[Vector search]
    C --> E[Retrieved candidates]
    D --> E
    E --> F{Reranking enabled?}
    F -->|Yes| G[Cross-encoder reranking]
    F -->|No| H[Select top passages]
    G --> I[Select top 5 passages]
    H --> I
    I --> J[LLM generates answer]
    J --> K[Answer with numbered citations]
    K --> L[Open source PDF page]
    L --> M[Highlight supporting passage]
```

### 3. Evaluation

The retrieval experiments compare BM25, vector search, hybrid retrieval, and reranking configurations.

RAGAS is also available for on-demand evaluation of generated answers.

## Retrieval experiments

I evaluated the retrieval methods on a dataset of **80 questions across 10 AI research papers**:

- 30 questions for tuning.
- 50 questions for testing.
- Hyperparameters were tuned using the tuning set.
- The results below are calculated on the 50 test questions.

### Results

| Retrieval method | nDCG@5 | Recall@5 | MRR | Latency |
|---|---:|---:|---:|---:|
| **BM25** | **0.651** | **0.78** | **0.646** | **8 ms** |
| BM25 + reranking | 0.633 | 0.69 | 0.647 | 1.5 s |
| Hybrid + reranking | 0.633 | 0.69 | 0.647 | 1.5 s |
| Vector + reranking | 0.632 | 0.75 | 0.612 | 1.3 s |
| Hybrid (RRF) | 0.611 | 0.72 | 0.617 | 30 ms |
| Vector | 0.505 | 0.65 | 0.468 | 20 ms |

### Observations

- BM25 achieved the highest nDCG@5 and Recall@5 in this benchmark, with substantially lower latency than the reranked configurations.
- Reranking improved vector search nDCG@5 by 0.127. The reported 95% confidence interval for this improvement was 0.038–0.217.
- Reranking did not show a reliable improvement for BM25 or hybrid retrieval.
- Hybrid retrieval with reranking produced the same scores as BM25 with reranking. With the weights used in this experiment, both methods supplied the reranker with the same candidates.

**Why BM25 is the default choice:** On this particular dataset, it provided the strongest retrieval scores while remaining much faster. Semantic search is still available when questions use different wording from the papers.

### Experimental limitations

These results should be interpreted with some caution:

- The experiment design was revised after earlier test runs, so the reported scores may be optimistic.
- Questions often reuse terminology from the source papers, which may favor BM25.
- Reranked methods reuse the tuned settings of their respective base retrieval methods.
- Results come from a relatively small dataset of 10 papers and should not be treated as evidence of performance on all scientific literature.

Hybrid search is retained in the experimental code but is not exposed as an application option. Its results did not justify the additional complexity in this benchmark.

## System architecture

The main components are organized as follows:

```mermaid
flowchart TB
    U[User] --> UI[HTML / CSS / JavaScript]
    UI --> API[FastAPI backend]

    API --> LIB[PDF library management]
    API --> ING[Document ingestion]
    API --> QA[Question answering]
    API --> EVAL[Evaluation]

    ING --> PDF[PyMuPDF extraction]
    PDF --> CH[Text chunking]
    CH --> EMB[Sentence embeddings]
    EMB --> DB[(ChromaDB)]
    CH --> BM[BM25 index]

    QA --> RET[BM25 or semantic retrieval]
    DB --> RET
    BM --> RET
    RET --> RR[Optional cross-encoder reranking]
    RR --> LLM[Groq LLM]
    LLM --> ANS[Answer and citations]
    ANS --> PDFVIEW[PDF viewer and passage highlighting]

    EVAL --> BENCH[Retrieval benchmark]
    EVAL --> RAGAS[RAGAS evaluation]
```

## Tech stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| PDF processing | PyMuPDF |
| Text splitting | LangChain text splitters |
| Vector database | ChromaDB |
| Embedding model | `all-MiniLM-L6-v2` |
| Keyword retrieval | BM25 |
| Reranking | `ms-marco-MiniLM-L-6-v2` cross-encoder |
| LLM | `openai/gpt-oss-20b` through Groq |
| Answer evaluation | RAGAS |

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/SaraBerrazouane/research-mate.git
cd research-mate
```

### 2. Create and activate a virtual environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API key

Create your environment file:

```bash
copy .env.example .env
```

On Linux or macOS, use:

```bash
cp .env.example .env
```

Add your Groq API key to `.env`, following the variable name in `.env.example`.

Get an API key from [Groq Console](https://console.groq.com/keys).

### 5. Start the application

```bash
uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Reproduce the retrieval experiments

Download the research papers used in the benchmark:

```bash
python scripts/download_papers.py
```

Run the experiments:

```bash
python scripts/run_experiments.py --skip-ragas
```

The `--skip-ragas` option skips answer evaluation and runs the retrieval experiments.

## Project structure

```text
research-mate/
├── app/
│   ├── main.py
│   └── ...
├── scripts/
│   ├── download_papers.py
│   └── run_experiments.py
├── requirements.txt
├── .env.example
└── README.md
```


---

**Author:** [Sara Berrazouane](https://github.com/SaraBerrazouane)

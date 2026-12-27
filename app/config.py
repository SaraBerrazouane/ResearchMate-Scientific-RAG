"""
Central configuration for ResearchMate.
Loads environment variables from `.env` and defines default paths and parameters.
"""

from pathlib import Path
import json
import os
from dotenv import load_dotenv

# Fix broken SSL_CERT_FILE / REQUESTS_CA_BUNDLE env vars on Windows/Conda
# (e.g. when pointing to a missing .pem file, which breaks httpx/huggingface_hub)
for _ssl_var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
    _val = os.environ.get(_ssl_var)
    if _val and not Path(_val).exists():
        os.environ.pop(_ssl_var, None)

if "SSL_CERT_FILE" not in os.environ:
    try:
        import certifi
        os.environ["SSL_CERT_FILE"] = certifi.where()
    except ImportError:
        pass

# Base project directory (research-mate/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env file if present
load_dotenv(BASE_DIR / ".env")

# Directories
DATA_DIR = BASE_DIR / "data"
PAPERS_DIR = DATA_DIR / "papers"           # Evaluation arXiv papers (used by scripts/)
USER_PAPERS_DIR = DATA_DIR / "user_papers" # User-uploaded PDFs (used by the web app)
CHROMA_DIR = DATA_DIR / "chroma_db"
EVAL_DIR = DATA_DIR / "eval"
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = RESULTS_DIR / "charts"
STATIC_DIR = BASE_DIR / "static"

# Ensure required directories exist
for _dir in [PAPERS_DIR, USER_PAPERS_DIR, CHROMA_DIR, EVAL_DIR, RESULTS_DIR, CHARTS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


class Settings:
    """Application settings loaded from environment variables with sensible defaults."""

    # LLM settings
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq")
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "1024"))

    # Local Hugging Face models
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Chunking
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))

    # Retrieval & Reranking
    VECTOR_TOP_K: int = int(os.getenv("VECTOR_TOP_K", "15"))
    BM25_TOP_K: int = int(os.getenv("BM25_TOP_K", "15"))
    RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "5"))
    RRF_WEIGHT_VECTOR: float = float(os.getenv("RRF_WEIGHT_VECTOR", "0.5"))
    RRF_WEIGHT_BM25: float = float(os.getenv("RRF_WEIGHT_BM25", "0.5"))
    RRF_K: int = int(os.getenv("RRF_K", "60"))
    DEFAULT_RETRIEVAL_MODE: str = os.getenv("DEFAULT_RETRIEVAL_MODE", "hybrid_rerank")
    MODE_CONFIGS: dict = {}

    # Auth & rate limits (Render requires DEMO_PASSWORD)
    DEMO_PASSWORD: str = os.getenv("DEMO_PASSWORD", "")
    SESSION_SECRET: str = os.getenv("SESSION_SECRET", "")
    IS_RENDER: bool = bool(os.getenv("RENDER", ""))
    RATE_LIMIT_ASK_PER_HOUR: int = int(os.getenv("RATE_LIMIT_ASK_PER_HOUR", "20"))
    RATE_LIMIT_EVAL_PER_HOUR: int = int(os.getenv("RATE_LIMIT_EVAL_PER_HOUR", "5"))

    # Server
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", "8000"))


def _apply_best_config(cfg: Settings) -> None:
    """If `results/best_config.json` exists from tuning, apply its retrieval/chunking defaults."""
    best_path = RESULTS_DIR / "best_config.json"
    if best_path.exists():
        try:
            data = json.loads(best_path.read_text(encoding="utf-8"))
            for key in (
                "CHUNK_SIZE",
                "CHUNK_OVERLAP",
                "VECTOR_TOP_K",
                "BM25_TOP_K",
                "RERANK_TOP_K",
                "RRF_WEIGHT_VECTOR",
                "RRF_WEIGHT_BM25",
                "DEFAULT_RETRIEVAL_MODE",
                "MODE_CONFIGS",
            ):
                if key in data:
                    setattr(cfg, key, data[key])
        except Exception:
            pass


settings = Settings()
_apply_best_config(settings)

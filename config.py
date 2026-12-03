"""Central configuration: paths, model names, hyper-parameters and seeds."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# ---------------------------------------------------------------- paths
DATA_DIR = ROOT / "data"
PROCESSED_PATH = DATA_DIR / "processed" / "qasper_subset.json"
INDEX_DIR = DATA_DIR / "index"
UPLOAD_DIR = DATA_DIR / "uploads"
CACHE_DIR = DATA_DIR / "cache"
LLM_CACHE_DIR = CACHE_DIR / "llm"
RESULTS_DIR = DATA_DIR / "results"
EVAL_ROWS_PATH = RESULTS_DIR / "eval_rows.jsonl"
EVAL_SUMMARY_PATH = RESULTS_DIR / "eval_summary.json"
ABLATIONS_PATH = RESULTS_DIR / "ablations.json"
ABLATION_ROWS_DIR = RESULTS_DIR / "ablation_rows"
DEMO_CACHE_PATH = RESULTS_DIR / "demo_cache.json"
MODELS_DIR = ROOT / "models"
DETECTOR_PATH = MODELS_DIR / "detector.joblib"
DETECTOR_REPORT_PATH = MODELS_DIR / "detector_report.json"
REPORT_DIR = ROOT / "report_assets"
ASSETS_DIR = ROOT / "assets"

for _d in (PROCESSED_PATH.parent, INDEX_DIR, UPLOAD_DIR, LLM_CACHE_DIR, RESULTS_DIR,
           ABLATION_ROWS_DIR, MODELS_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- dataset
QASPER_NAME = "allenai/qasper"
QASPER_PARQUET_REVISION = "refs/convert/parquet"
N_PAPERS = 60
N_EVAL = 150  # raised from 60: 60 gave only ~48 labeled citations for the detector
N_ABLATION = 30
UNANSWERABLE_FRACTION = 0.2  # share of unanswerable questions in the eval sample
SEED = 42

# ---------------------------------------------------------------- models
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
DEVICE = "cpu"

# LLM provider: Groq if GROQ_API_KEY is set, otherwise Gemini. LLM_PROVIDER=groq|gemini forces one.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").strip().lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")  # listed via /models on 2026-10-09
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")  # verified available 2026-10-09
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 400
LLM_TIMEOUT_S = 60
LLM_MAX_RETRIES = 6
LLM_SLEEP_SECONDS = float(os.getenv("LLM_SLEEP_SECONDS", "4.2"))  # min gap between live calls (free tier: 15 RPM)
SELF_CONSISTENCY_SAMPLES = 3
SELF_CONSISTENCY_TEMPERATURE = 0.7

# ---------------------------------------------------------------- retrieval / generation
TOP_K = 5
ALPHA = 0.5  # weight of BM25 in the hybrid score
RETRIEVAL_MODES = ("bm25", "dense", "hybrid")
CHUNKING_STRATEGIES = ("paragraph", "fixed", "section")
FIXED_CHUNK_TOKENS = 200
FIXED_CHUNK_OVERLAP = 50
SECTION_MAX_WORDS = 350
PASSAGE_PROMPT_MAX_WORDS = 220  # truncate very long passages inside the prompt

# ---------------------------------------------------------------- verification / evaluation
NLI_THRESHOLD = 0.5
ANSWER_F1_CORRECT = 0.5
EVIDENCE_MATCH_OVERLAP = 0.6
DETECTOR_TEST_SIZE = 0.3
DETECTOR_TARGET_RECALL = 0.8
DETECTOR_CV_FOLDS = 5
DETECTOR_FN_WEIGHT = 2.0  # extra weight on the "unsupported" class

# ---------------------------------------------------------------- demo
DEMO_N_QUESTIONS = 8
DEMO_PDF_URL = "https://arxiv.org/pdf/1810.04805"  # BERT (open access)
DEMO_PDF_PATH = UPLOAD_DIR / "bert_1810.04805.pdf"


def hf_models_cached() -> bool:
    """True if both HF models already exist in the local hub cache."""
    hub = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    names = [EMBED_MODEL, NLI_MODEL]
    return all((hub / ("models--" + n.replace("/", "--"))).exists() for n in names)


# Work fully offline once the models are on disk (avoids network hangs in demo mode).
if hf_models_cached() and PROCESSED_PATH.exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

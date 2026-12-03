"""Central settings, read once from environment variables / .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))

LLM_MODE = os.getenv("LLM_MODE", "live").lower()            # "live" | "mock"
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
# Groq retired the two Llama defaults on 2026-08-16; these are the replacements Groq names. Always confirm with scripts/check_llm.py.
WORKER_MODEL = os.getenv("WORKER_MODEL", "openai/gpt-oss-120b")
REVIEW_MODEL = os.getenv("REVIEW_MODEL", "openai/gpt-oss-20b")
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")   # only sent to gpt-oss style reasoning models
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))
LLM_CONCURRENCY = int(os.getenv("LLM_CONCURRENCY", "3"))
GATE_MODE = os.getenv("GATE_MODE", "auto").lower()          # "llm" | "trained" | "auto" (trained if models/gate.json exists)
FAILOVER = os.getenv("FAILOVER", "1") == "1"                # switch to the other model if one is out of quota
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "")            # empty = the other of WORKER_MODEL / REVIEW_MODEL

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'vayntrix.db'}")
PORT = int(os.getenv("PORT", "8000"))

# Guard rails for a public, login-free endpoint
MAX_JOBS_PER_HOUR = int(os.getenv("MAX_JOBS_PER_HOUR", "120"))
MAX_CONCURRENT_JOBS = int(os.getenv("MAX_CONCURRENT_JOBS", "3"))
MAX_TOKENS_PER_JOB = int(os.getenv("MAX_TOKENS_PER_JOB", "60000"))

# Tests only: the source checker normally refuses private / loopback addresses.
ALLOW_PRIVATE_FETCH = os.getenv("ALLOW_PRIVATE_FETCH", "0") == "1"

# Analysis parameters (documented in README)
OVERSPEND_Z = 1.0          # category is "overspending" if z >= this against its own 12-month baseline ...
OVERSPEND_MIN_PCT = 10.0   # ... and is at least this % above that baseline mean
MODZ_THRESHOLD = 3.5       # Iglewicz & Hoaglin modified z-score cut-off

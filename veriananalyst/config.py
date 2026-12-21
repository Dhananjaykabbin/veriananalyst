"""Central settings. Everything can be overridden with environment variables / .env."""
import os
from dataclasses import dataclass
from pathlib import Path

try:  # python-dotenv is optional at import time so tests run without it
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _normalize_ollama_url(raw: str) -> str:
    url = (raw or "http://localhost:11434/v1").strip().rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


@dataclass
class Settings:
    db_path: Path
    provider: str = "auto"        # auto | anthropic | openai | gemini | ollama | demo
    embedder: str = "auto"        # auto | openai | hash
    vector_store: str = "auto"    # auto | simple | chroma
    max_attempts: int = 3         # bounded correction loop
    max_rows: int = 200
    query_timeout_s: float = 5.0
    llm_timeout_s: float = 30.0
    top_k: int = 4
    llm_verify: bool = True
    llm_answer: bool = False      # fast deterministic answer formatting by default
    cache_size: int = 128         # normalized question LRU cache (0 disables)
    anthropic_model: str = "claude-sonnet-5-5"
    openai_model: str = "gpt-4o-mini"
    gemini_model: str = "gemini-3.1-flash-lite"
    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434/v1"


def load_settings(**overrides) -> Settings:
    s = Settings(
        db_path=Path(os.getenv("VERI_DB_PATH", ROOT / "data" / "shop.db")),
        provider=os.getenv("LLM_PROVIDER", "auto").strip().lower(),
        embedder=os.getenv("EMBEDDER", "auto").strip().lower(),
        vector_store=os.getenv("VECTOR_STORE", "auto").strip().lower(),
        max_attempts=max(1, _env_int("MAX_ATTEMPTS", 3)),
        max_rows=max(1, _env_int("MAX_ROWS", 200)),
        llm_timeout_s=float(max(5, _env_int("LLM_TIMEOUT_S", 30))),
        top_k=max(1, _env_int("TOP_K", 4)),
        llm_verify=_env_bool("LLM_VERIFY", True),
        llm_answer=_env_bool("LLM_ANSWER", False),
        cache_size=max(0, _env_int("CACHE_SIZE", 128)),
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        ollama_base_url=_normalize_ollama_url(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")),
    )
    for key, value in overrides.items():
        if value is not None:
            setattr(s, key, value)
    s.db_path = Path(s.db_path)
    return s

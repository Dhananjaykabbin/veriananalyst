"""FastAPI service. Run: uvicorn veriananalyst.api:app --reload"""
import os
import threading
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .cli import build_agent
from .config import load_settings
from .llm import LLMError

app = FastAPI(
    title="VeriAnalyst",
    description="Self-correcting natural-language-to-SQL analyst with read-only execution guards and telemetry.",
    version="2.0.0",
)

_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_metrics_lock = threading.Lock()
_metrics = {"requests_total": 0, "cache_hits": 0, "errors_total": 0, "total_latency_ms": 0.0}


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="Natural-language analytics question.")


@lru_cache(maxsize=1)
def get_agent():
    return build_agent(load_settings())


@app.get("/health")
def health():
    try:
        agent = get_agent()
        return {
            "status": "ok",
            "agent_ready": True,
            "provider": getattr(agent.llm, "name", ""),
            "model": getattr(agent.llm, "model", ""),
            "vector_store": getattr(agent.retriever.store, "name", ""),
            "embedder": getattr(agent.retriever.store.embedder, "name", ""),
        }
    except LLMError as exc:
        return {"status": "ok", "agent_ready": False, "detail": str(exc)}


@app.get("/metrics")
def metrics():
    with _metrics_lock:
        total = _metrics["requests_total"]
        hits = _metrics["cache_hits"]
        avg_ms = round(_metrics["total_latency_ms"] / total, 2) if total else 0.0
        return {
            "requests_total": total,
            "cache_hits": hits,
            "cache_hit_rate": round(hits / total, 3) if total else 0.0,
            "errors_total": _metrics["errors_total"],
            "avg_latency_ms": avg_ms,
        }


@app.post("/cache/clear")
def clear_cache():
    try:
        get_agent().clear_cache()
    except LLMError:
        pass
    return {"status": "cleared"}


@app.post("/ask")
def ask(req: AskRequest):
    try:
        agent = get_agent()
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    res = agent.ask(req.question)
    with _metrics_lock:
        _metrics["requests_total"] += 1
        _metrics["total_latency_ms"] += res.total_ms
        if res.cache_hit:
            _metrics["cache_hits"] += 1
        if res.status in {"failed", "error"}:
            _metrics["errors_total"] += 1
    return res.to_dict()

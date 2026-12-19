"""FastAPI service. Run: uvicorn veriananalyst.api:app --reload"""
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .cli import build_agent
from .config import load_settings
from .llm import LLMError

app = FastAPI(title="VeriAnalyst", version="1.0.0")


class AskRequest(BaseModel):
    question: str


@lru_cache(maxsize=1)
def get_agent():
    return build_agent(load_settings())


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskRequest):
    try:
        agent = get_agent()
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return agent.ask(req.question).to_dict()

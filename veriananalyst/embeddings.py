"""Embedders. 'hash' works fully offline; 'openai' gives better semantic retrieval."""
import hashlib
import logging
import math
import os
import re
from typing import List, Sequence

log = logging.getLogger(__name__)
_STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "is", "are", "and", "or", "by", "what", "which",
         "who", "how", "me", "show", "give", "each", "per", "with", "from", "was", "were", "do", "does"}


def _tokens(text: str) -> List[str]:
    out = []
    for raw in re.findall(r"[a-z0-9_]+", text.lower()):
        parts = [raw] + (raw.split("_") if "_" in raw else [])
        for p in parts:
            if p in _STOP or not p:
                continue
            if len(p) > 3 and p.endswith("s"):
                p = p[:-1]
            out.append(p)
    return out


class HashEmbedder:
    """Deterministic bag-of-words (+bigrams) hashing embedder. No network, no downloads."""

    name = "hash384"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _idx(self, token: str) -> int:
        return int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16) % self.dim

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            toks = _tokens(text)
            for t in toks:
                vec[self._idx(t)] += 1.0
            for a, b in zip(toks, toks[1:]):
                vec[self._idx(a + " " + b)] += 0.5
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class OpenAIEmbedder:
    name = "openai-te3s"

    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI  # imported lazily

        self.client = OpenAI()
        self.model = model

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        resp = self.client.embeddings.create(model=self.model, input=list(texts))
        return [list(d.embedding) for d in resp.data]


def get_embedder(kind: str = "auto"):
    kind = (kind or "auto").lower()
    if kind == "hash":
        return HashEmbedder()
    if kind in ("openai", "auto") and os.getenv("OPENAI_API_KEY"):
        try:
            return OpenAIEmbedder()
        except Exception as exc:  # missing package, bad config...
            log.warning("OpenAI embedder unavailable (%s); using offline hash embedder.", exc)
    return HashEmbedder()

"""Vector stores behind one tiny interface: ChromaDB if available, else a numpy store."""
import importlib.util
import logging
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .database import BUSINESS_RULES, read_schema
from .embeddings import HashEmbedder, get_embedder

log = logging.getLogger(__name__)
_CHROMA_OK: Optional[bool] = None


def chroma_is_usable() -> bool:
    """Probe ChromaDB in an isolated subprocess so native Rust/C++ crashes cannot kill the host process."""
    global _CHROMA_OK
    if _CHROMA_OK is not None:
        return _CHROMA_OK
    if importlib.util.find_spec("chromadb") is None:
        _CHROMA_OK = False
        return False
    probe = (
        "import chromadb; "
        "c = chromadb.EphemeralClient(); "
        "col = c.get_or_create_collection(name='probe_col'); "
        "col.add(ids=['a'], documents=['ok'], embeddings=[[0.1, 0.2]])"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, timeout=20)
        _CHROMA_OK = proc.returncode == 0
    except Exception:
        _CHROMA_OK = False
    if not _CHROMA_OK:
        log.warning("ChromaDB native backend failed self-check; falling back to numpy SimpleStore.")
    return _CHROMA_OK


@dataclass
class Hit:
    id: str
    text: str
    meta: Dict = field(default_factory=dict)
    score: float = 0.0


class SimpleStore:
    name = "simple"

    def __init__(self, embedder):
        self.embedder = embedder
        self.ids: List[str] = []
        self.docs: List[str] = []
        self.metas: List[Dict] = []
        self.matrix = np.zeros((0, 0))

    def add(self, ids: Sequence[str], docs: Sequence[str], metas: Sequence[Dict]) -> None:
        self.ids, self.docs, self.metas = list(ids), list(docs), list(metas)
        self.matrix = np.array(self.embedder.embed(self.docs), dtype=float)

    def query(self, text: str, k: int) -> List[Hit]:
        if not self.ids:
            return []
        q = np.array(self.embedder.embed([text])[0], dtype=float)
        norms = np.linalg.norm(self.matrix, axis=1) * (np.linalg.norm(q) or 1.0)
        scores = (self.matrix @ q) / np.where(norms == 0, 1.0, norms)
        order = np.argsort(-scores)[:k]
        return [Hit(self.ids[i], self.docs[i], self.metas[i], float(scores[i])) for i in order]


class ChromaStore:
    name = "chroma"

    def __init__(self, embedder):
        import chromadb  # raises ImportError if not installed

        self.embedder = embedder
        self.client = chromadb.EphemeralClient()
        self.col = self.client.get_or_create_collection(name="veri_" + uuid.uuid4().hex[:12])

    def add(self, ids, docs, metas) -> None:
        self.col.add(ids=list(ids), documents=list(docs),
                     embeddings=self.embedder.embed(list(docs)), metadatas=list(metas))

    def query(self, text: str, k: int) -> List[Hit]:
        n = max(1, min(k, self.col.count()))
        res = self.col.query(query_embeddings=self.embedder.embed([text]), n_results=n)
        ids, docs = res["ids"][0], res["documents"][0]
        metas, dists = res["metadatas"][0], res["distances"][0]
        return [Hit(i, d, dict(m or {}), -float(s)) for i, d, m, s in zip(ids, docs, metas, dists)]


def make_store(kind: str, embedder):
    kind = (kind or "auto").lower()
    if kind == "chroma":
        if chroma_is_usable():
            try:
                return ChromaStore(embedder)
            except Exception as exc:
                log.warning("ChromaDB not usable (%s); falling back to the numpy store.", exc)
        else:
            log.warning("ChromaDB requested but failed self-check; falling back to the numpy store.")
    # 'auto' uses SimpleStore directly: sub-millisecond startup, exact cosine search, zero native crashes.
    return SimpleStore(embedder)


class Retriever:
    """Indexes table descriptions + business rules; returns the most relevant for a question."""

    def __init__(self, db_path, embedder_kind="auto", store_kind="auto", top_k=4):
        self.top_k = top_k
        self.tables = read_schema(db_path)
        ids, docs, metas = [], [], []
        for t in self.tables:
            ids.append(f"table:{t.name}")
            docs.append(t.detail())
            metas.append({"kind": "table"})
        for i, rule in enumerate(BUSINESS_RULES):
            ids.append(f"rule:{i}")
            docs.append("Business rule: " + rule)
            metas.append({"kind": "rule"})
        embedder = get_embedder(embedder_kind)
        try:
            self.store = make_store(store_kind, embedder)
            self.store.add(ids, docs, metas)
        except Exception as exc:  # e.g. an invalid OpenAI key during indexing
            log.warning("Index build failed with %s (%s); using offline fallback.", embedder.name, exc)
            self.store = SimpleStore(HashEmbedder())
            self.store.add(ids, docs, metas)

    @property
    def schema_overview(self) -> str:
        return "\n".join(t.overview() for t in self.tables)

    def retrieve(self, question: str) -> List[Hit]:
        return self.store.query(question, self.top_k)

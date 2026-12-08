"""Small RAG over the repo's own PDFs: BM25 + fastembed dense vectors, fused with RRF.

No vector database: ~300 chunks fit in a NumPy matrix. Dense vectors use
``BAAI/bge-small-en-v1.5`` (ONNX via fastembed, CPU). If the model cannot be downloaded the index
falls back to BM25 only and says so.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .llm import complete
from .paths import CACHE_DIR, PROJECTS

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
SYSTEM_PROMPT = ("You answer questions about a set of data-science case-study documents. Use ONLY the numbered "
                 "context passages. Cite passages like [1]. If the context does not contain the answer, say so.")


@dataclass(frozen=True)
class Chunk:
    doc: str
    page: int
    text: str


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower())


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) <= size:
        return [text] if text else []
    out, i = [], 0
    while i < len(text):
        j = min(len(text), i + size)
        if j < len(text):  # prefer to cut at a sentence/line end
            cut = max(text.rfind(". ", i, j), text.rfind("\n", i, j))
            if cut > i + size // 2:
                j = cut + 1
        out.append(text[i:j].strip())
        if j >= len(text):
            break
        i = max(j - overlap, i + 1)
    return [c for c in out if c]


def extract_chunks(root: Path = PROJECTS) -> list[Chunk]:
    from pypdf import PdfReader
    chunks: list[Chunk] = []
    for p in sorted(root.rglob("*.pdf")):
        try:
            reader = PdfReader(str(p))
            for n, page in enumerate(reader.pages, start=1):
                for c in chunk_text(page.extract_text() or ""):
                    chunks.append(Chunk(p.name, n, c))
        except Exception:  # noqa: BLE001  (a corrupt PDF must not take the index down)
            continue
    return chunks


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion over ranked lists of ids (best first)."""
    score: dict[int, float] = {}
    for r in rankings:
        for pos, i in enumerate(r):
            score[i] = score.get(i, 0.0) + 1.0 / (k + pos + 1)
    return sorted(score.items(), key=lambda t: -t[1])


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray | None = None, embedder=None):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        self.vectors = vectors
        self._embedder = embedder

    @property
    def dense(self) -> bool:
        return self.vectors is not None

    def bm25_rank(self, query: str, n: int = 20) -> list[int]:
        s = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(-s)[:n] if s[i] > 0]

    def dense_rank(self, query: str, n: int = 20) -> list[int]:
        if not self.dense:
            return []
        q = np.array(list(self._embedder.embed([QUERY_PREFIX + query])), dtype=np.float32)[0]
        return [int(i) for i in np.argsort(-(self.vectors @ q))[:n]]

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[tuple[Chunk, float]]:
        if mode == "bm25" or not self.dense:
            ids = [(i, 0.0) for i in self.bm25_rank(query, k)]
        elif mode == "dense":
            ids = [(i, 0.0) for i in self.dense_rank(query, k)]
        else:
            ids = rrf([self.bm25_rank(query), self.dense_rank(query)])[:k]
        return [(self.chunks[i], s) for i, s in ids]


def _embed_all(chunks: list[Chunk], embedder) -> np.ndarray:
    key = hashlib.sha1("".join(c.text for c in chunks).encode(), usedforsecurity=False).hexdigest()[:16]
    cache = CACHE_DIR / f"rag_vectors_{EMBED_MODEL.replace('/', '_')}_{key}.npy"
    if cache.exists():
        return np.load(cache)
    v = np.array(list(embedder.embed([c.text for c in chunks], batch_size=16)), dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache, v)
    return v


def build_index(root: Path = PROJECTS, use_dense: bool = True) -> tuple[Index, str]:
    """Returns (index, status message). Never raises on embedding-model problems."""
    chunks = extract_chunks(root)
    if not chunks:
        raise RuntimeError("No PDF text found under the case-study folders.")
    if not use_dense:
        return Index(chunks), "BM25 only"
    try:
        from fastembed import TextEmbedding
        emb = TextEmbedding(EMBED_MODEL)
        return Index(chunks, _embed_all(chunks, emb), emb), f"Hybrid: BM25 + {EMBED_MODEL}"
    except Exception as e:  # noqa: BLE001  (offline, disk, ONNX issues)
        return Index(chunks), f"BM25 only (dense model unavailable: {type(e).__name__})"


def build_prompt(question: str, hits: list[tuple[Chunk, float]]) -> str:
    ctx = "\n\n".join(f"[{i}] ({c.doc}, p.{c.page})\n{c.text}" for i, (c, _) in enumerate(hits, start=1))
    return f"Context:\n{ctx}\n\nQuestion: {question}"


def answer(question: str, hits, provider: str, api_key: str, model: str) -> str:
    return complete(provider, api_key, model, SYSTEM_PROMPT, build_prompt(question, hits))


# Hand-written benchmark: question -> filename fragment(s) of a document that contains the answer.
BENCHMARK: list[tuple[str, tuple[str, ...]]] = [
    ("How is the combined fuel consumption computed from city and highway driving?", ("Dataset_Description.pdf",)),
    ("Which ad dataset columns contain missing values?", ("Dataset Overview",)),
    ("Which clustering techniques are compared for country segmentation?", ("Approach Doc.pdf",)),
    ("Which privacy regulations motivate blurring licence plates?", ("Approach Document_ License",)),
    ("What is the target variable for YouTube Shorts performance?", ("YouTube Shorts Performance Prediction_ Approach", "Dataset Description_ YouTube")),
    ("Which embedding model and vector database does the RAG assignment use?", ("RAG_Assignment_Complete",)),
    ("What is the class imbalance ratio of the ad click training data?", ("ad_click_prediction",)),
    ("How many train, validation and test images does the plate dataset have?", ("Dataset Description_.pdf", "vertopal")),
    ("Why use an autoencoder for ad targeting?", ("Ad Targeting Optimization_ Approach",)),
    ("Which regression models predict vehicle CO2 emissions?", ("co2-emission-case-study",)),
    ("How should outliers be handled before clustering countries?", ("Approach Doc.pdf",)),
    ("What does upload hour have to do with Shorts engagement?", ("tube-shorts", "YouTube Shorts Performance Prediction_ Approach")),
    ("Which technique counters a rare positive class when predicting clicks?", ("ad_click_prediction",)),
    ("What trade-off between speed and accuracy justifies the small detector size?", ("Approach Document_ License", "vertopal")),
    ("Where do the documentation texts for the retrieval assistant come from?", ("RAG_Assignment_Complete",)),
    ("How are clips labelled high, medium or low for engagement?", ("YouTube Shorts Performance Prediction_ Approach", "tube-shorts")),
    ("What lowers the dimensionality of the country indicators before grouping?", ("Approach Doc.pdf",)),
]


def benchmark(index: Index, k: int = 5) -> dict[str, dict[str, float]]:
    """hit@k and MRR@k per retrieval mode on BENCHMARK (document-level relevance)."""
    modes = ["bm25"] + (["dense", "hybrid"] if index.dense else [])
    out = {}
    for m in modes:
        hits, rr = 0, 0.0
        for q, frags in BENCHMARK:
            res = index.search(q, k, m)
            pos = next((i for i, (c, _) in enumerate(res) if any(f in c.doc for f in frags)), None)
            if pos is not None:
                hits += 1
                rr += 1 / (pos + 1)
        out[m] = {"hit@k": hits / len(BENCHMARK), "mrr": rr / len(BENCHMARK)}
    return out

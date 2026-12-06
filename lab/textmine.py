"""Text-mining toolkit: cleaning, stop-word removal and TF-IDF on a corpus (repo PDFs or an upload).

The notebook's source .docx is not available anywhere public, so this runs the same pipeline on text
you provide (.docx / .txt / pasted) or on the repo's own case-study PDFs.
"""
from __future__ import annotations

import io
import re
import zipfile
from xml.etree import (
    ElementTree,  # nosec B405 - input is parsed only after size checks, no entity expansion needed
)

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

MAX_DOCX_BYTES = 20_000_000


def docx_text(data: bytes) -> str:
    """Extract paragraph text from a .docx without extra dependencies."""
    if len(data) > MAX_DOCX_BYTES:
        raise ValueError("File too large.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if z.getinfo("word/document.xml").file_size > 50_000_000:
                raise ValueError("Document XML too large.")
            root = ElementTree.fromstring(z.read("word/document.xml"))  # nosec B314 - size-capped, local upload
    except (zipfile.BadZipFile, KeyError) as e:
        raise ValueError("Not a valid .docx file.") from e
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paras = ["".join(t.text or "" for t in p.iter(ns + "t")) for p in root.iter(ns + "p")]
    return "\n".join(p for p in paras if p.strip())


def raw_tokens(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def clean_tokens(text: str, stop: bool = True, min_len: int = 3) -> list[str]:
    text = re.sub(r"https?://\S+|www\.\S+", " ", text.lower())
    toks = re.findall(r"[a-z]+", text)
    return [t for t in toks if len(t) >= min_len and not (stop and t in ENGLISH_STOP_WORDS)]


def pipeline_stats(text: str) -> dict:
    raw, clean = raw_tokens(text), clean_tokens(text)
    return {"raw_tokens": len(raw), "clean_tokens": len(clean), "raw_vocab": len({t.lower() for t in raw}),
            "clean_vocab": len(set(clean)), "removed_pct": 1 - len(clean) / max(len(raw), 1)}


def top_terms(text: str, n: int = 20) -> pd.DataFrame:
    return (pd.Series(clean_tokens(text)).value_counts().head(n).rename_axis("Term")
            .reset_index(name="Count"))


def distinctive_terms(corpus: dict[str, str], n: int = 5) -> pd.DataFrame:
    """Highest-TF-IDF terms per document (what makes each document different from the others)."""
    if len(corpus) < 2:
        raise ValueError("Need at least two documents for TF-IDF.")
    names = list(corpus)
    vec = TfidfVectorizer(tokenizer=clean_tokens, lowercase=False, token_pattern=None, max_df=0.8, min_df=1,
                          sublinear_tf=True)
    X = vec.fit_transform([corpus[k] for k in names])
    terms = vec.get_feature_names_out()
    rows = []
    for i, k in enumerate(names):
        row = X[i].toarray().ravel()
        top = row.argsort()[::-1][:n]
        rows.append({"Document": k, "Distinctive terms": ", ".join(terms[j] for j in top if row[j] > 0)})
    return pd.DataFrame(rows)


def repo_corpus(root=None) -> dict[str, str]:
    from pypdf import PdfReader

    from .paths import PROJECTS
    out = {}
    for p in sorted((root or PROJECTS).rglob("*.pdf")):
        try:
            txt = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
        except Exception:  # noqa: BLE001
            continue
        if len(txt) > 500:
            out[p.name] = txt
    return out

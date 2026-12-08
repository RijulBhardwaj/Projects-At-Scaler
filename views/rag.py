import streamlit as st

from lab import llm, rag
from lab.ui import notebook_buttons, page_header


@st.cache_resource(show_spinner="Indexing the repo PDFs (first run downloads a 130 MB embedding model)...")
def _index(use_dense: bool):
    return rag.build_index(use_dense=use_dense)


@st.cache_data(show_spinner="Scoring the benchmark...")
def _bench(use_dense: bool):
    idx, _ = _index(use_dense)
    return rag.benchmark(idx)


def _secret(name):
    try:
        return st.secrets.get(name, "")
    except Exception:  # noqa: BLE001  (no secrets file)
        return ""


def render():
    page_header("rag", "Corpus: the PDFs in this repo. Retrieval: BM25 + BGE-small (fastembed) fused with RRF. No vector DB.")
    notebook_buttons("rag")
    with st.sidebar:
        st.header("Answer generation (optional)")
        provider = st.selectbox("Provider", list(llm.PROVIDERS))
        model = st.selectbox("Model", llm.PROVIDERS[provider]["models"])
        key = st.text_input(f"{provider} API key", type="password",
                            value=_secret("ANTHROPIC_API_KEY" if provider == "Anthropic" else "OPENAI_API_KEY"),
                            help="Used only for this session's requests. Not stored.")
        dense = st.toggle("Dense embeddings", value=True, help="Off = BM25 only (instant, no model download).")
    idx, status = _index(dense)
    st.caption(f"Index: {len(idx.chunks)} chunks from {len({c.doc for c in idx.chunks})} PDFs. {status}.")
    mode = st.radio("Retrieval", ["hybrid", "bm25", "dense"], horizontal=True)
    k = st.slider("Passages", 3, 8, 5)
    q = st.text_input("Ask about the case studies", placeholder="Which clustering methods are compared for countries?")
    if q:
        hits = idx.search(q, k, mode)
        if not hits:
            st.info("No passage matched. Try different words.")
        else:
            if key:
                try:
                    with st.spinner("Asking the model..."):
                        st.markdown(rag.answer(q, hits, provider, key, model))
                except llm.LLMError as e:
                    st.error(str(e))
            else:
                st.info("No API key: showing retrieved passages only. Paste a key in the sidebar for a written answer.")
            for i, (c, _) in enumerate(hits, start=1):
                with st.expander(f"[{i}] {c.doc} (page {c.page})", expanded=not key and i <= 2):
                    st.write(c.text)
    with st.expander("Retrieval benchmark (12 + 5 hand-written questions, document-level)"):
        res = _bench(dense)
        st.dataframe([{"Mode": m, "Hit@5": v["hit@k"], "MRR@5": v["mrr"]} for m, v in res.items()],
                     hide_index=True, width="stretch")
        st.caption(f"{len(rag.BENCHMARK)} questions written by hand; a hit means a top-5 passage comes from a document "
                   "that contains the answer. Small and easy, so differences between modes are not significant.")

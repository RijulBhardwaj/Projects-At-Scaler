import plotly.express as px
import streamlit as st

from lab import textmine
from lab.ui import metric_cards, notebook_buttons, page_header


@st.cache_data(show_spinner="Reading the repo PDFs...")
def _repo():
    return textmine.repo_corpus()


def render():
    page_header("sales", "The notebook's .docx is not public; run the same cleaning and TF-IDF steps on your text "
                         "or on the repo's own PDFs.")
    notebook_buttons("sales")
    src = st.radio("Text source", ["Repo case-study PDFs", "Upload .docx / .txt", "Paste text"], horizontal=True)
    corpus: dict[str, str] = {}
    if src == "Repo case-study PDFs":
        corpus = _repo()
    elif src == "Upload .docx / .txt":
        up = st.file_uploader("Documents", type=["docx", "txt"], accept_multiple_files=True)
        for f in up or []:
            try:
                corpus[f.name] = textmine.docx_text(f.getvalue()) if f.name.endswith(".docx") \
                    else f.getvalue().decode("utf-8", "ignore")
            except ValueError as e:
                st.error(f"{f.name}: {e}")
    else:
        t = st.text_area("Text", height=160)
        if t.strip():
            corpus["pasted text"] = t
    if not corpus:
        st.info("Provide some text to analyse.")
        return
    names = list(corpus)
    pick = st.selectbox("Document for the cleaning pipeline", ["All documents"] + names)
    text = "\n".join(corpus.values()) if pick == "All documents" else corpus[pick]
    s = textmine.pipeline_stats(text)
    metric_cards([("Raw tokens", f"{s['raw_tokens']:,}"), ("After cleaning", f"{s['clean_tokens']:,}"),
                  ("Removed", f"{s['removed_pct']:.0%}"), ("Vocabulary", f"{s['raw_vocab']:,} -> {s['clean_vocab']:,}")])
    st.caption("Cleaning: lower-case, drop URLs, keep alphabetic tokens of 3+ letters, remove scikit-learn's English "
               "stop-words. (The notebook uses NLTK/spaCy; this runs without model downloads.)")
    top = textmine.top_terms(text, st.slider("Top terms", 5, 40, 20))
    st.plotly_chart(px.bar(top, x="Count", y="Term", orientation="h", title="Most frequent terms after cleaning")
                    .update_yaxes(categoryorder="total ascending"), width="stretch")
    if len(corpus) >= 2:
        st.subheader("What makes each document distinctive (TF-IDF)")
        st.dataframe(textmine.distinctive_terms(corpus), hide_index=True, width="stretch")

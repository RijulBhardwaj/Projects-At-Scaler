import pandas as pd
import streamlit as st

from lab.catalog import CASES
from lab.paths import PROJECTS


def render():
    st.title("Case Study Lab")
    st.markdown(
        "Ten applied-ML case studies from *Projects at Scaler*, turned into one hub. Cases whose data is in "
        "the repo are **interactive**: filter the data, see the key charts, check held-out model metrics "
        "and read insights computed live. The rest have a clean notebook summary that says exactly what "
        "is missing.")
    live = [c for c in CASES if c.interactive]
    c1, c2, c3 = st.columns(3)
    c1.metric("Case studies", len(CASES))
    c2.metric("Interactive pages", len(live))
    c3.metric("Summary pages", len(CASES) - len(live))
    rows = [{"Case study": c.title, "Folder": c.folder[:38] + ("..." if len(c.folder) > 38 else ""),
             "Notebook": c.notebook, "Data": c.data, "Answers": c.question,
             "Page": c.page, "Type": "Interactive" if c.interactive else "Summary"} for c in CASES]
    st.subheader("Inventory")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Content root: `{PROJECTS.name}/`. The IPL CSV is not in the repo; "
               "it is fetched once at runtime and cached.")
    st.subheader("Reading the numbers")
    st.markdown(
        "- Every metric is labelled with what it was measured on (held-out test split, cross-validation "
        "on the training split, or in-sample for clustering).\n"
        "- Where a notebook's reported score was inflated by target leakage, the page shows both numbers "
        "(see *YouTube Shorts*).\n"
        "- No API key is needed for any analysis. The RAG page can write answers if you paste your own key; "
        "retrieval works without one.\n"
        "- Datasets that are not in the repo (IPL, Cricsheet ball-by-ball, Amazon, plate images) are downloaded at runtime "
        "from public sources, with their licences shown on each page.")

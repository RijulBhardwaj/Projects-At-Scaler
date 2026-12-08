import pandas as pd
import plotly.express as px
import streamlit as st

from lab import amazon as A
from lab.ui import metric_cards, notebook_buttons, page_header


@st.cache_data(show_spinner="Downloading the Amazon dataset from Hugging Face (once)...")
def _load():
    return A.clean(pd.read_csv(A.download()))


@st.cache_resource(show_spinner="Building recommenders...")
def _rec(_prods, _inter, key):
    return A.Recommender(_prods, _inter)


@st.cache_data(show_spinner="Running leave-one-out evaluation...")
def _loo(_prods, _inter, k, alpha):
    return A.leave_one_out(_prods, _inter, k=k, alpha=alpha)


def render():
    page_header("amazon", "Data: public Hugging Face mirror of the Kaggle Amazon Sales Dataset, downloaded at runtime.")
    notebook_buttons("amazon")
    st.caption(A.LICENSE_NOTE)
    try:
        prods, inter = _load()
    except A.DataUnavailable as e:
        st.error(f"{e} Check your network and reload.")
        return
    e = A.eda(prods, inter)
    metric_cards([("Products", f"{e['products']:,}"), ("Reviewers", f"{e['users']:,}"),
                  ("Reviewer-product pairs", f"{e['interactions']:,}"), ("Reviewers with 2+ products", f"{e['users_ge2']:,}")],
                 {"Reviewers with 2+ products": "Only these can be evaluated or personalised with collaborative filtering."})
    st.warning(f"Matrix sparsity {e['sparsity']:.2%}; median {e['median_per_user']:.0f} product per reviewer. The data has no "
               "per-user star ratings, so 'interaction' means 'reviewed this product'.")
    rec = _rec(prods, inter, len(inter))
    t1, t2, t3 = st.tabs(["Similar products (new users)", "For a returning reviewer", "Evaluation (held out)"])
    with t1:
        name = st.selectbox("Product", prods.product_name.tolist(), format_func=lambda s: s[:90])
        pid = prods.loc[prods.product_name == name, "product_id"].iloc[0]
        st.dataframe(rec.similar(pid), hide_index=True, width="stretch")
        st.caption("Content-based (TF-IDF over name, category and description): works with zero history, so it is the cold-start answer.")
    with t2:
        multi = sorted(u for u in rec.users if rec.UI[rec.users[u]].nnz >= 2)
        user = st.selectbox("Reviewer id (2+ products)", multi[:500])
        method = st.radio("Method", A.METHODS, index=3, horizontal=True)
        alpha = st.slider("Hybrid weight on collaborative", 0.0, 1.0, 0.5, 0.1)
        hist = rec.history_idx(user)
        st.markdown("**Already reviewed**")
        st.dataframe(prods.iloc[hist][["product_name", "main_category"]], hide_index=True, width="stretch")
        st.markdown("**Recommended next**")
        st.dataframe(rec.recommend(hist, method, 10, alpha), hide_index=True, width="stretch")
    with t3:
        k = st.slider("k", 5, 20, 10)
        alpha_e = st.slider("Hybrid weight (collaborative)", 0.0, 1.0, 0.5, 0.1, key="ae")
        res = _loo(prods, inter, k, alpha_e)
        st.dataframe(res.style.format({c: "{:.1%}" for c in res.columns if c.startswith(("Hit", "MRR"))}),
                     hide_index=True, width="stretch")
        st.plotly_chart(px.bar(res, x="Method", y=[f"Hit@{k}", f"Hit@{k} excl. variants"], barmode="group",
                               title=f"Hit@{k}: does the held-out product appear in the top {k}?"), width="stretch")
        st.caption("Leave-one-out: one reviewed product per reviewer is hidden (the co-review matrix is rebuilt without it) "
                   "and must be recovered. 'Variants' are held-out products that are near-duplicates "
                   "(TF-IDF cosine >= 0.8) of something already reviewed, e.g. another colour; they inflate scores, "
                   "so the harder column excludes them. Random 600-reviewer sample, seed 0. Popularity scores 0 because "
                   "no product has more than a handful of reviewers.")

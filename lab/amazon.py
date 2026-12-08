"""Amazon product recommender (content-based, item-item collaborative, hybrid) with leave-one-out evaluation.

Data: the public Hugging Face mirror ``jason1966/ahmedsayed564_amazon-sales-dataset`` of the Kaggle
"Amazon Sales Dataset" (the notebook's ``amazon.csv``). The mirror's licence field is ``unknown``, so the file
is downloaded at runtime and never committed. Each row is one product with comma-joined reviewer ids; there is
no per-user star rating, so interactions are implicit ("this user reviewed this product").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

REPO = "jason1966/ahmedsayed564_amazon-sales-dataset"
FILE = "Amazon.csv"
REVISION = "74103c08f3b85696044e0ab4a2985f2227a8b17c"  # pinned commit of the mirror
LICENSE_NOTE = ("The Hugging Face mirror lists its licence as 'unknown' (original: Kaggle, "
                "ahmedsayed564/amazon-sales-dataset). It is downloaded at runtime for analysis and is not "
                "redistributed by this repo.")


class DataUnavailable(RuntimeError):
    pass


def download() -> str:
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION, etag_timeout=30)
    except Exception as e:
        raise DataUnavailable(f"Could not download the Amazon dataset ({type(e).__name__}: {e}).") from e


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[₹,%]", "", regex=True), errors="coerce")


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (products, interactions). Products are de-duplicated by product_id."""
    need = {"product_id", "product_name", "category", "rating", "rating_count", "about_product", "user_id",
            "actual_price", "discounted_price", "discount_percentage"}
    if need - set(raw.columns):
        raise DataUnavailable(f"File is missing columns: {sorted(need - set(raw.columns))}")
    r = raw.copy()
    for c in ("rating", "rating_count", "actual_price", "discounted_price", "discount_percentage"):
        r[c] = _num(r[c])
    r["main_category"] = r.category.astype(str).str.split("|").str[0]
    r["text"] = (r.product_name.fillna("") + " " + r.category.fillna("").str.replace("|", " ", regex=False)
                 + " " + r.about_product.fillna(""))
    prods = r.drop_duplicates("product_id").reset_index(drop=True)
    inter = (r[["product_id", "user_id"]].dropna().assign(user_id=lambda x: x.user_id.str.split(","))
             .explode("user_id"))
    inter["user_id"] = inter.user_id.str.strip()
    inter = inter[inter.user_id != ""].drop_duplicates().reset_index(drop=True)
    inter = inter[inter.product_id.isin(prods.product_id)]
    return prods, inter


class Recommender:
    def __init__(self, prods: pd.DataFrame, inter: pd.DataFrame):
        self.prods = prods.reset_index(drop=True)
        self.pid = {p: i for i, p in enumerate(self.prods.product_id)}
        self.tfidf = TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2),
                                     min_df=2, sublinear_tf=True)
        self.X = normalize(self.tfidf.fit_transform(self.prods.text))
        self.users = {u: i for i, u in enumerate(inter.user_id.unique())}
        rows = inter.user_id.map(self.users).to_numpy()
        cols = inter.product_id.map(self.pid).to_numpy()
        self.UI = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                                    shape=(len(self.users), len(self.prods)))
        self.pop = np.asarray(self.UI.sum(axis=0)).ravel() + 1e-3 * self.prods.rating_count.fillna(0).to_numpy() / 1e5
        self._cf = None

    @property
    def cf_sim(self):
        """Item-item cosine similarity from co-reviews (dense, ~1.3k x 1.3k)."""
        if self._cf is None:
            ii = normalize(self.UI.T.tocsr())
            self._cf = (ii @ ii.T).toarray()
            np.fill_diagonal(self._cf, 0.0)
        return self._cf

    def history_idx(self, user: str) -> list[int]:
        return self.UI[self.users[user]].indices.tolist()

    def content_scores(self, hist: list[int]) -> np.ndarray:
        if not hist:
            return np.zeros(len(self.prods))
        prof = normalize(sparse.csr_matrix(self.X[hist].mean(axis=0)))
        return np.asarray((self.X @ prof.T).todense()).ravel()

    def cf_scores(self, hist: list[int]) -> np.ndarray:
        return self.cf_sim[hist].sum(axis=0) if hist else np.zeros(len(self.prods))

    def scores(self, hist: list[int], method: str, alpha: float = 0.5) -> np.ndarray:
        if method == "popularity":
            return self.pop.copy()
        if method == "content":
            return self.content_scores(hist)
        if method == "collaborative":
            return self.cf_scores(hist) + 1e-6 * self.pop  # popularity breaks ties among zeros
        if method == "hybrid":
            c, f = self.content_scores(hist), self.cf_scores(hist)
            f = f / f.max() if f.max() > 0 else f
            c = c / c.max() if c.max() > 0 else c
            return alpha * f + (1 - alpha) * c + 1e-6 * self.pop
        raise ValueError(method)

    def recommend(self, hist: list[int], method: str = "hybrid", k: int = 10, alpha: float = 0.5) -> pd.DataFrame:
        s = self.scores(hist, method, alpha)
        s[hist] = -np.inf
        top = np.argsort(-s)[:k]
        out = self.prods.iloc[top][["product_id", "product_name", "main_category", "rating", "discounted_price"]]
        return out.assign(score=s[top]).reset_index(drop=True)

    def similar(self, product_id: str, k: int = 8) -> pd.DataFrame:
        i = self.pid[product_id]
        return self.recommend([i], "content", k)


METHODS = ["popularity", "content", "collaborative", "hybrid"]


def leave_one_out(prods: pd.DataFrame, inter: pd.DataFrame, k: int = 10, seed: int = 0, alpha: float = 0.5,
                  max_users: int = 600) -> pd.DataFrame:
    """Hold out one reviewed product per user (users with >= 2). Models never see the held-out pair:
    the TF-IDF is item-only, the co-review matrix is rebuilt without the held-out interactions."""
    rng = np.random.default_rng(seed)
    cnt = inter.groupby("user_id").product_id.nunique()
    eligible = cnt[cnt >= 2].index.to_numpy()
    if len(eligible) < 20:
        raise ValueError("Too few users with two or more reviewed products to evaluate.")
    users = rng.choice(eligible, min(max_users, len(eligible)), replace=False)
    held = {}
    for u, g in inter[inter.user_id.isin(users)].groupby("user_id"):
        held[u] = g.product_id.iloc[rng.integers(len(g))]
    mask = inter.apply(lambda r: held.get(r.user_id) == r.product_id, axis=1)
    rec = Recommender(prods, inter[~mask])
    # "variant" = held-out product is a near-duplicate (TF-IDF cosine >= 0.8) of something the user already
    # reviewed, e.g. the same item in another colour. Those are easy; report the harder remainder separately.
    variant = {}
    for u, p in held.items():
        hist = rec.history_idx(u)
        variant[u] = bool(hist) and float((rec.X[hist] @ rec.X[rec.pid[p]].T).max()) >= 0.8
    rows = []
    for m in METHODS:
        hits, rr, hard_hits, n_hard = 0, 0.0, 0, 0
        for u, p in held.items():
            hist = rec.history_idx(u)
            s = rec.scores(hist, m, alpha)
            s[hist] = -np.inf
            rank = int((s > s[rec.pid[p]]).sum()) + 1
            hits += rank <= k
            rr += 1 / rank if rank <= k else 0.0
            if not variant[u]:
                n_hard += 1
                hard_hits += rank <= k
        rows.append({"Method": m, f"Hit@{k}": hits / len(held), f"MRR@{k}": rr / len(held),
                     f"Hit@{k} excl. variants": hard_hits / max(n_hard, 1), "Users": len(held),
                     "Non-variant users": n_hard})
    return pd.DataFrame(rows)


def eda(prods: pd.DataFrame, inter: pd.DataFrame) -> dict:
    per_user = inter.groupby("user_id").size()
    per_prod = inter.groupby("product_id").size()
    return {"products": len(prods), "users": inter.user_id.nunique(), "interactions": len(inter),
            "users_ge2": int((per_user >= 2).sum()), "median_per_user": float(per_user.median()),
            "max_per_product": int(per_prod.max()),
            "sparsity": 1 - len(inter) / (inter.user_id.nunique() * len(prods))}

"""Tests for the v2 features. No network, no LLM: everything external is faked."""
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from lab import amazon, llm, plates, rag, textmine, winprob

# ------------------------------------------------------------------ plates (pure logic)


def test_iou_and_ap():
    assert plates.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert plates.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    flags, n = plates.match_detections([(0, 0, 10, 10, 0.9), (50, 50, 60, 60, 0.4)], [(0, 0, 10, 11)])
    assert n == 1 and [f for _, f in flags] == [True, False]
    assert plates.average_precision(flags, n) == pytest.approx(1.0)
    assert plates.average_precision([], 2) == 0.0


def test_decode_and_blur():
    # one anchor: cx=320, cy=320, w=100, h=40 on a 640 canvas, score 0.9; image is 640x640 (scale 1)
    out = np.zeros((1, 5, 3), np.float32)
    out[0, :, 0] = [320, 320, 100, 40, 0.9]
    out[0, :, 1] = [320, 320, 100, 40, 0.8]  # duplicate removed by NMS
    out[0, :, 2] = [10, 10, 5, 5, 0.01]      # below confidence
    boxes = plates.decode(out, 1.0, (0, 0), (640, 640, 3))
    assert len(boxes) == 1 and boxes[0][:4] == pytest.approx((270, 300, 370, 340))
    img = (np.random.default_rng(0).integers(0, 255, (640, 640, 3))).astype(np.uint8)
    blurred = plates.blur_boxes(img, boxes)
    assert np.array_equal(blurred[:100], img[:100])          # outside untouched
    assert blurred[300:340, 270:370].std() < img[300:340, 270:370].std()


def test_letterbox_shape():
    x, scale, pad = plates.letterbox(np.zeros((100, 200, 3), np.uint8))
    assert x.shape == (1, 3, 640, 640) and scale == 3.2 and pad[0] == 0 and pad[1] == 160


def test_normalize_and_similarity():
    assert plates.normalize_text("51F-698.81") == "51F69881"
    assert plates.char_similarity("ABC", "ABC") == 1.0


# ------------------------------------------------------------------ winprob


def _fake_raw(n_matches=140, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_matches):
        season = 2015 + m // 20
        date = f"{season}-04-{1 + m % 28:02d}"
        for inn, (bat, bowl) in enumerate([("A", "B"), ("B", "A")], start=1):
            wk = 0
            for _ in range(120):
                w = int(rng.random() < 0.04 and wk < 9)
                wk += w
                rows.append(dict(match_id=m, start_date=date, venue="V, City", innings=inn, batting_team=bat,
                                 bowling_team=bowl, runs_off_bat=int(rng.choice([0, 1, 1, 2, 4, 6])), extras=0,
                                 wides=np.nan, noballs=np.nan, wicket_type="bowled" if w else np.nan,
                                 player_dismissed="x" if w else np.nan))
    return pd.DataFrame(rows)


def test_build_states_and_fit():
    s = winprob.build_states(_fake_raw())
    assert {"runs_needed", "balls_left", "chase_win"} <= set(s.columns)
    assert (s.runs_needed > 0).all() and (s.balls_left > 0).all() and (s.wickets_lost < 10).all()
    # label is constant within a match and no state leaks the final score
    assert s.groupby("match_id").chase_win.nunique().max() == 1
    res = winprob.fit(s, test_from=2019)
    assert res.n_test_matches > 10 and len(res.table) == 4
    assert res.test_pred.p_full.between(0, 1).all()
    easy = winprob.what_if(res, 150, 140, 18.0, 1)["full"]
    hard = winprob.what_if(res, 220, 60, 15.0, 7)["full"]
    assert easy > hard
    assert winprob.what_if(res, 100, 100, 10.0, 0)["full"] == 1.0


def test_shortened_and_tied_matches_dropped():
    raw = _fake_raw(60)
    raw = raw[~((raw.match_id == 3) & (raw.innings == 2) & (raw.index % 120 > 30))]  # abandoned chase
    s = winprob.build_states(raw)
    assert 3 not in set(s.match_id)


# ------------------------------------------------------------------ RAG


def test_chunking_and_rrf():
    chunks = rag.chunk_text("Sentence one. " * 200, size=300, overlap=50)
    assert len(chunks) > 5 and all(len(c) <= 300 for c in chunks)
    assert rag.chunk_text("  ") == []
    fused = rag.rrf([[5, 1, 3], [5, 2, 9]])
    assert fused[0][0] == 5 and {i for i, _ in fused} == {1, 2, 3, 5, 9}


class _FakeEmbedder:
    def embed(self, texts, batch_size=16):
        for t in texts:
            v = np.zeros(8, np.float32)
            v[sum(map(ord, t)) % 8] = 1.0
            yield v


def _idx(dense=True):
    ch = [rag.Chunk("a.pdf", 1, "silhouette score for kmeans clustering of countries"),
          rag.Chunk("b.pdf", 2, "yolo detects license plates and blurs them"),
          rag.Chunk("c.pdf", 1, "random forest predicts vehicle co2 emissions")]
    v = np.array(list(_FakeEmbedder().embed([c.text for c in ch])), np.float32) if dense else None
    return rag.Index(ch, v, _FakeEmbedder() if dense else None)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_search_modes(mode):
    hits = _idx().search("which model detects license plates", 2, mode)
    assert hits and (mode == "dense" or hits[0][0].doc == "b.pdf")


def test_bm25_only_fallback_and_prompt():
    idx = _idx(dense=False)
    hits = idx.search("kmeans clustering", 2, "hybrid")
    assert hits[0][0].doc == "a.pdf"
    p = rag.build_prompt("q?", hits)
    assert "[1] (a.pdf, p.1)" in p and p.endswith("Question: q?")


def test_answer_uses_llm_and_errors(monkeypatch):
    seen = {}

    def fake(provider, key, model, system, user, **k):
        seen.update(provider=provider, key=key, model=model, user=user)
        return "Answer [1]"
    monkeypatch.setattr(rag, "complete", fake)
    assert rag.answer("q", _idx().search("kmeans", 1), "Anthropic", "k", "claude-sonnet-5-5") == "Answer [1]"
    assert "kmeans" in seen["user"]
    with pytest.raises(llm.LLMError):
        llm.complete("Anthropic", "", "m", "s", "u")


def test_llm_http_error_hides_key(monkeypatch):
    import requests

    class R:
        status_code = 401

        def raise_for_status(self):
            raise requests.HTTPError(response=self)
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: R())
    with pytest.raises(llm.LLMError) as e:
        llm.complete("OpenAI", "sk-secret", "m", "s", "u")
    assert "sk-secret" not in str(e.value) and "401" in str(e.value)


def test_benchmark_runs():
    res = rag.benchmark(_idx())
    assert set(res) == {"bm25", "dense", "hybrid"} and all(0 <= v["hit@k"] <= 1 for v in res.values())


# ------------------------------------------------------------------ Amazon


def _fake_amazon():
    rows = []
    cats = ["Electronics|Cables", "Home|Kitchen", "Toys|Games"]
    for i in range(60):
        users = ",".join(f"U{(i + j) % 40}" for j in range(3))
        rows.append(dict(product_id=f"P{i}", product_name=f"{cats[i % 3].split('|')[1]} item {i}", category=cats[i % 3],
                         discounted_price="₹100", actual_price="₹200", discount_percentage="50%", rating="4.1",
                         rating_count="1,000", about_product=f"great {cats[i % 3].split('|')[1]} product number {i}",
                         user_id=users))
    return pd.DataFrame(rows)


def test_amazon_clean_and_loo():
    prods, inter = amazon.clean(_fake_amazon())
    assert len(prods) == 60 and inter.user_id.nunique() == 40 and prods.rating_count.iloc[0] == 1000
    e = amazon.eda(prods, inter)
    assert e["users"] == 40 and e["users_ge2"] == 40
    res = amazon.leave_one_out(prods, inter, k=10, max_users=30)
    assert list(res.Method) == amazon.METHODS and res["Hit@10"].between(0, 1).all()
    rec = amazon.Recommender(prods, inter)
    r = rec.recommend(rec.history_idx("U1"), "hybrid", 5)
    assert len(r) == 5 and not set(r.product_id) & set(prods.iloc[rec.history_idx("U1")].product_id)
    assert len(rec.similar("P0")) == 8


def test_amazon_missing_columns():
    with pytest.raises(amazon.DataUnavailable):
        amazon.clean(pd.DataFrame({"a": [1]}))


# ------------------------------------------------------------------ text mining


def test_docx_and_tfidf(tmp_path):
    import zipfile
    p = tmp_path / "t.docx"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/'
                   '2006/main"><w:body><w:p><w:r><w:t>Campaign sales rose</w:t></w:r></w:p></w:body></w:document>')
    assert textmine.docx_text(p.read_bytes()) == "Campaign sales rose"
    with pytest.raises(ValueError):
        textmine.docx_text(b"not a zip")
    s = textmine.pipeline_stats("The quick brown fox, see https://x.com and the dog")
    assert s["clean_tokens"] == 4 and s["raw_tokens"] == 9
    d = textmine.distinctive_terms({"a": "apple banana apple", "b": "cherry banana cherry"})
    assert "apple" in d.iloc[0]["Distinctive terms"]


# ------------------------------------------------------------------ pages (AppTest, everything faked)

T = 240


def _page(src):
    at = AppTest.from_function(src, default_timeout=T).run()
    return at


def test_rag_page_bm25_only(monkeypatch):
    def app():
        import numpy as np  # noqa: F401

        from lab import rag
        from views import rag as v
        idx = rag.Index([rag.Chunk("a.pdf", 1, "kmeans silhouette clustering countries"),
                         rag.Chunk("b.pdf", 1, "yolo plates"), rag.Chunk("c.pdf", 1, "co2 forest")])
        rag.build_index = lambda use_dense=True: (idx, "BM25 only (test)")
        v.render()
    at = _page(app)
    assert not at.exception
    at.text_input[0].set_value("kmeans clustering").run()
    assert not at.exception
    assert any("No API key" in i.value for i in at.info)


def test_text_mining_page_paste():
    def app():
        from views import textmining
        textmining.render()
    at = _page(app)
    assert not at.exception
    at.radio[0].set_value("Paste text").run()
    at.text_area[0].set_value("Sales campaign performance improved after the campaign launch").run()
    assert not at.exception and len(at.metric) == 4


def test_amazon_page_download_failure(monkeypatch):
    def app():
        from lab import amazon as A
        from views import amazon as v

        def boom():
            raise A.DataUnavailable("Could not download the Amazon dataset (test).")
        A.download = boom
        v.render()
    at = _page(app)
    assert any("Could not download" in e.value for e in at.error)


def test_plates_page_download_failure():
    def app():
        from lab import plates as P
        from views import plates as v

        def boom():
            raise P.PlatesUnavailable("Could not download detector (test).")
        P.detector_session = boom
        v.render()
    at = _page(app)
    assert any("Could not download" in e.value for e in at.error)


def test_ipl_inplay_page_download_failure(tmp_path):
    def app():
        from lab import winprob as W
        from views import ipl as v

        def boom(*a, **k):
            raise W.DataUnavailable("Could not download Cricsheet (test).")
        W.load_raw = boom
        v.render()
    at = _page(app)
    at.radio[0].set_value("In-play win probability (ball-by-ball)").run()
    assert any("Could not download" in e.value for e in at.error)


@pytest.mark.network
def test_live_sources_reachable():
    import urllib.request
    assert urllib.request.urlopen(winprob.ZIP_URL, timeout=30).status == 200  # noqa: S310

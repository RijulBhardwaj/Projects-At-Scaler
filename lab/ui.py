"""Small shared Streamlit helpers (kept out of the analytics modules)."""
from __future__ import annotations

import streamlit as st

from .catalog import BY_SLUG, notebook_files
from .paths import github_link


def page_header(slug: str, note: str | None = None):
    case = BY_SLUG[slug]
    st.title(case.title)
    st.markdown(f"**Business question:** {case.question}")
    st.caption(f"Technique: {case.technique} · Data: {case.data}")
    if note:
        st.caption(note)
    return case


def notebook_buttons(slug: str):
    case = BY_SLUG[slug]
    cols = st.columns(min(4, 1 + len(case.extra_files)))
    files = notebook_files(case)
    if files:
        cols[0].link_button("Open notebook / export", github_link(files[0]), width="stretch")
    for i, name in enumerate(case.extra_files[:3], start=1):
        p = case.folder_path / name
        if p.exists():
            cols[i].link_button(name if len(name) < 34 else name[:31] + "...", github_link(p),
                                width="stretch")


def insights_box(items: list[str], title: str = "Headline insights (computed live from the current selection)"):
    st.subheader(title)
    for it in items:
        st.markdown(f"- {it}")


def metric_cards(pairs: list[tuple[str, str]], help_: dict[str, str] | None = None):
    cols = st.columns(len(pairs))
    for col, (label, value) in zip(cols, pairs):
        col.metric(label, value, help=(help_ or {}).get(label))

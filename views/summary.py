"""Summary page for case studies whose data (or key) is not in the repo."""
import streamlit as st

from lab.catalog import BY_SLUG, plate_images
from lab.ui import notebook_buttons, page_header


def render(slug: str):
    case = page_header(slug)
    st.info("Summary page: " + case.blocked)
    notebook_buttons(slug)
    st.subheader("What the notebook does")
    for item in case.approach:
        st.markdown(f"- {item}")
    if slug == "plates":
        imgs = plate_images()
        if imgs:
            st.subheader("Artifacts that ship in the repo")
            cols = st.columns(len(imgs))
            for col, (name, path) in zip(cols, imgs):
                col.image(str(path), caption=f"Training run {name}", width="stretch")
    st.caption("Data status: " + case.data)


def make(slug: str):
    """Build a zero-argument page callable for st.Page."""
    def page():
        render(slug)
    page.__name__ = f"summary_{slug}"
    return page

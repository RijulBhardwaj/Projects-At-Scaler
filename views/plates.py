import cv2
import streamlit as st

from lab import plates as P
from lab.catalog import plate_images
from lab.ui import metric_cards, notebook_buttons, page_header


@st.cache_resource(show_spinner="Downloading detector (10 MB) and OCR models...")
def _load():
    return P.detector_session(), P.ocr_engine()


@st.cache_data(show_spinner="Downloading evaluation set...")
def _eval_frame():
    return P.load_eval_frame()


def _bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def render():
    page_header("plates", "Detector: YOLO11-nano ONNX from Hugging Face (AGPL-3.0). OCR: RapidOCR. "
                          "Test images: CC BY 4.0 dataset. All downloaded at runtime.")
    notebook_buttons("plates")
    try:
        _load()
    except P.PlatesUnavailable as e:
        st.error(f"{e} Check your network and reload.")
        return
    t1, t2, t3 = st.tabs(["Try it", "Benchmark", "About the notebook"])
    with t1:
        conf = st.slider("Detection confidence", 0.1, 0.9, 0.25, 0.05)
        up = st.file_uploader("Upload a street photo", type=["jpg", "jpeg", "png"])
        use_sample = st.button("Use a random test-set photo")
        img = None
        if up is not None:
            try:
                img = P.decode_image(up.getvalue())
            except ValueError:
                st.error("Could not read that image.")
        elif use_sample:
            try:
                df = _eval_frame()
                img = P.decode_image(df.sample(1).iloc[0].image["bytes"])
            except (P.PlatesUnavailable, ValueError) as e:
                st.error(str(e))
        if img is not None:
            boxes = P.detect(img, conf)
            c1, c2 = st.columns(2)
            c1.image(img[:, :, ::-1], caption="Original", width="stretch")
            c2.image(P.blur_boxes(img, boxes)[:, :, ::-1], caption=f"Blurred ({len(boxes)} plate(s))", width="stretch")
            for i, b in enumerate(boxes, start=1):
                st.write(f"Plate {i}: confidence {b[4]:.2f}, OCR read: `{P.read_plate(P.crop(img, b)) or '(nothing)'}`")
            if not boxes:
                st.info("No plate found at this confidence.")
        st.caption("Privacy note: processing happens in this session; nothing is stored.")
    with t2:
        n = st.slider("Images to evaluate", 20, 200, 40, 20)
        if st.button("Run benchmark"):
            bar = st.progress(0.0)
            try:
                r = P.evaluate(_eval_frame(), n=n, progress=bar.progress)
            except P.PlatesUnavailable as e:
                st.error(str(e))
                return
            metric_cards([("Detection precision", f"{r.precision:.1%}"), ("Detection recall", f"{r.recall:.1%}"),
                          ("AP@IoU0.5", f"{r.ap50:.3f}"), ("ms / image (CPU)", f"{r.ms_per_image:.0f}")])
            metric_cards([("OCR exact match", f"{r.ocr_exact:.1%}"), ("OCR label contained", f"{r.ocr_contains:.1%}"),
                          ("OCR char similarity", f"{r.ocr_char_sim:.2f}")])
            st.caption(f"{r.n_images} random test images, {r.n_plates} plates, seed 0.")
        st.markdown(
            "**Reference run, 150 random test images (153 plates):** precision 100%, recall 99.3%, AP@0.5 0.993; "
            "OCR (on ground-truth boxes) exact match 24.5%, label contained in the read 34.0%, character similarity 0.58.")
        st.warning("Detection is near-perfect but the detector's training data is not documented, so this test set may "
                   "overlap it: treat 0.99 as an upper bound. The OCR labels in this dataset are partial or noisy "
                   "(some multi-line plates are labelled with one line), so the OCR scores understate real accuracy but "
                   "are still low: small, blurry crops are hard for a general-purpose OCR.")
    with t3:
        st.markdown("The notebook fine-tunes **YOLOv8-S** on 23,681 images that are not in the repo. The repo's "
                    "`yolov8s.pt` is the generic COCO checkpoint (no plate class), so this page uses a published "
                    "plate detector instead and says so.")
        imgs = plate_images()
        if imgs:
            cols = st.columns(len(imgs))
            for col, (name, path) in zip(cols, imgs):
                col.image(str(path), caption=f"Training run {name}", width="stretch")

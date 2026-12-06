"""License-plate detection, blurring and OCR on CPU (ONNX only, no PyTorch).

Detector: ``morsetechlab/yolov11-license-plate-detection`` (YOLO11-nano ONNX, AGPL-3.0), downloaded at
runtime from the Hugging Face Hub. OCR: RapidOCR (PaddleOCR models on onnxruntime, Apache-2.0).
Evaluation data: ``sonnetechnology/license-plate-text-recognition-full`` test split (CC BY 4.0),
downloaded at runtime. Nothing here is committed to the repo.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

DET_REPO = "morsetechlab/yolov11-license-plate-detection"
DET_FILE = "license-plate-finetune-v1n.onnx"
EVAL_REPO = "sonnetechnology/license-plate-text-recognition-full"
EVAL_FILE = "data/test-00000-of-00001-a359b6560048e51f.parquet"
INPUT_SIZE = 640
REVISIONS = {  # pinned commits so a changed upstream file cannot silently alter results
    DET_REPO: "251a30d7daedca065f56e04b0af04052c907c68f",
    EVAL_REPO: "e9eeda1872046de715d36de41d326e7a4e7d4634",
}


class PlatesUnavailable(RuntimeError):
    pass


def _hub_download(repo_id: str, filename: str, repo_type: str):
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id, filename, repo_type=repo_type, revision=REVISIONS[repo_id], etag_timeout=30)
    except Exception as e:  # network, auth, missing file
        raise PlatesUnavailable(f"Could not download {repo_id}/{filename} ({type(e).__name__}: {e}).") from e


@lru_cache(maxsize=1)
def detector_session():
    import onnxruntime as ort
    path = _hub_download(DET_REPO, DET_FILE, "model")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR()
    except Exception as e:
        raise PlatesUnavailable(f"OCR engine unavailable ({type(e).__name__}: {e}).") from e


def letterbox(img: np.ndarray, size: int = INPUT_SIZE):
    """Resize keeping aspect ratio, pad to a square. Returns (tensor, scale, (pad_x, pad_y))."""
    import cv2
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas[py:py + nh, px:px + nw] = resized
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x), scale, (px, py)


def decode(output: np.ndarray, scale: float, pad, shape, conf: float = 0.25, iou: float = 0.5):
    """YOLOv8/11 head output [1, 4+nc, N] -> list of (x1, y1, x2, y2, score) in image pixels."""
    import cv2
    p = output[0].T  # N x (4+nc)
    scores = p[:, 4:].max(axis=1)
    keep = scores >= conf
    p, scores = p[keep], scores[keep]
    if len(p) == 0:
        return []
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    x1 = (cx - w / 2 - pad[0]) / scale
    y1 = (cy - h / 2 - pad[1]) / scale
    x2 = (cx + w / 2 - pad[0]) / scale
    y2 = (cy + h / 2 - pad[1]) / scale
    H, W = shape[:2]
    boxes = np.stack([np.clip(x1, 0, W), np.clip(y1, 0, H), np.clip(x2, 0, W), np.clip(y2, 0, H)], 1)
    xywh = np.stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], 1)
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf, iou)
    return [(*map(float, boxes[i]), float(scores[i])) for i in np.array(idx).reshape(-1)]


def detect(img_bgr: np.ndarray, conf: float = 0.25, session=None):
    sess = session or detector_session()
    x, scale, pad = letterbox(img_bgr)
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    return decode(out, scale, pad, img_bgr.shape, conf)


def blur_boxes(img_bgr: np.ndarray, boxes, strength: int = 3) -> np.ndarray:
    """Gaussian-blur only inside each box; kernel grows with box size so text is unreadable."""
    import cv2
    out = img_bgr.copy()
    for x1, y1, x2, y2, *_ in boxes:
        x1, y1, x2, y2 = int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))
        if x2 <= x1 or y2 <= y1:
            continue
        k = max(3, (int(max(x2 - x1, y2 - y1) / 4) * strength // 3) | 1)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (k, k), 0)
    return out


def normalize_text(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def read_plate(crop_bgr: np.ndarray, engine=None) -> str:
    """OCR one plate crop. Multi-line plates are joined top to bottom."""
    if crop_bgr.size == 0:
        return ""
    import cv2
    h, w = crop_bgr.shape[:2]
    if w < 160:  # small plates OCR much better when upscaled
        f = 160 / w
        crop_bgr = cv2.resize(crop_bgr, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    res, _ = (engine or ocr_engine())(crop_bgr)
    if not res:
        return ""
    res = sorted(res, key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])))
    return normalize_text("".join(r[1] for r in res))


def crop(img_bgr: np.ndarray, box, margin: float = 0.05) -> np.ndarray:
    x1, y1, x2, y2 = box[:4]
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    H, W = img_bgr.shape[:2]
    return img_bgr[max(0, int(y1 - my)):min(H, int(y2 + my)), max(0, int(x1 - mx)):min(W, int(x2 + mx))]


def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match_detections(preds, gts, thr: float = 0.5):
    """Greedy match by score. Returns (tp flags aligned with preds sorted by score desc, n_gt)."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i][4])
    used, flags = set(), []
    for i in order:
        best, bj = 0.0, -1
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = iou(preds[i], g)
            if v > best:
                best, bj = v, j
        if best >= thr:
            used.add(bj)
            flags.append((preds[i][4], True))
        else:
            flags.append((preds[i][4], False))
    return flags, len(gts)


def average_precision(scored_flags: list[tuple[float, bool]], n_gt: int) -> float:
    """AP at a single IoU threshold (all-point interpolation)."""
    if n_gt == 0:
        return float("nan")
    fl = sorted(scored_flags, key=lambda t: -t[0])
    tp = np.cumsum([f for _, f in fl])
    fp = np.cumsum([not f for _, f in fl])
    if len(fl) == 0:
        return 0.0
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[1.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def char_similarity(a: str, b: str) -> float:
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b).ratio() if (a or b) else 1.0


@dataclass
class EvalResult:
    n_images: int
    n_plates: int
    precision: float
    recall: float
    ap50: float
    ocr_exact: float
    ocr_contains: float
    ocr_char_sim: float
    ms_per_image: float


def load_eval_frame():
    import pandas as pd
    return pd.read_parquet(_hub_download(EVAL_REPO, EVAL_FILE, "dataset"))


def decode_image(data: bytes) -> np.ndarray:
    import cv2
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Not a decodable image")
    return img


def evaluate(df, n: int = 200, conf: float = 0.25, seed: int = 0, progress=None) -> EvalResult:
    """Detection P/R/AP50 plus OCR scores on ground-truth boxes (OCR isolated from detection)."""
    import time
    sub = df.sample(min(n, len(df)), random_state=seed)
    flags, n_gt, tp, n_pred = [], 0, 0, 0
    ex = ct = n_ocr = 0
    sims = []
    t_total = 0.0
    eng = ocr_engine()
    for k, (_, r) in enumerate(sub.iterrows()):
        img = decode_image(r.image["bytes"])
        gts = [tuple(map(float, b)) for b in r.bbox]
        t0 = time.perf_counter()
        preds = detect(img, conf)
        t_total += time.perf_counter() - t0
        f, g = match_detections(preds, gts)
        flags += f
        n_gt += g
        n_pred += len(preds)
        tp += sum(1 for _, ok in f if ok)
        for box, label in zip(gts, r.target):
            truth = normalize_text(label)
            if not truth:
                continue
            read = read_plate(crop(img, box), eng)
            n_ocr += 1
            ex += read == truth
            ct += bool(read) and (truth in read or read in truth)
            sims.append(char_similarity(read, truth))
        if progress:
            progress((k + 1) / len(sub))
    return EvalResult(len(sub), n_gt, tp / max(n_pred, 1), tp / max(n_gt, 1),
                      average_precision(flags, n_gt), ex / max(n_ocr, 1), ct / max(n_ocr, 1),
                      float(np.mean(sims)) if sims else 0.0, 1000 * t_total / len(sub))


def image_to_png(img_bgr: np.ndarray) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img_bgr[:, :, ::-1]).save(buf, format="PNG")
    return buf.getvalue()

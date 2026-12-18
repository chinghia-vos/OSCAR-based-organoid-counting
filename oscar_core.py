"""OSCAR core pipeline (ported from the OSCAR Colab notebook).

Organoid Segmentation and Cell Approximation using Regression.
Requires the Python 3.7 / TF 2.2 / Keras 2.3.1 stack described in the Dockerfile.
"""
import math
import os
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

BUCKET = os.environ.get("OSCAR_BUCKET", "oscar_analysis_pipline_bucket")
CACHE_DIR = Path(os.environ.get("OSCAR_CACHE", str(Path.home() / ".cache" / "oscar")))
WEIGHTS = {
    "Cystic": "mask_rcnn_sphericalconfig_0150.h5",
    "Budded": "mask_rcnn_irregularconfig_0025.h5",
}
REGRESSION_MODEL = "mlr_model.sav"
ANCHOR_SCALES = [20, 42.0, 90.0, 162.0, 400]
MAGNIFYING_FACTOR = 1.5
PATCH = 512


# --------------------------------------------------------------------------
# Asset download
# --------------------------------------------------------------------------
def _download_blob(blob_name, dest):
    from google.cloud import storage

    try:
        client = storage.Client.create_anonymous_client()
        client.bucket(BUCKET).blob(blob_name).download_to_filename(str(dest))
    except Exception:
        # fall back to application default credentials (private bucket)
        client = storage.Client()
        client.bucket(BUCKET).blob(blob_name).download_to_filename(str(dest))


def ensure_assets(morphology):
    """Download weights + regression model into the cache (once)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = CACHE_DIR / WEIGHTS[morphology]
    if not weights_path.exists():
        _download_blob(WEIGHTS[morphology], weights_path)
    model_path = CACHE_DIR / REGRESSION_MODEL
    if not model_path.exists():
        _download_blob(REGRESSION_MODEL, model_path)
    return str(weights_path), str(model_path)


# --------------------------------------------------------------------------
# Stitching
# --------------------------------------------------------------------------
def split_list(a, n):
    k, m = divmod(len(a), n)
    return [a[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(n)]


def stitch_well(images):
    """Stitch overlapping images (list of BGR/gray arrays). Returns array or None."""
    stitcher = cv2.Stitcher_create(mode=1)
    stitcher.setPanoConfidenceThresh(0.475)
    status, result = stitcher.stitch(images)
    return result if status == 0 else None


# --------------------------------------------------------------------------
# Overlap handling between neighbouring patches
# --------------------------------------------------------------------------
def _nms_alg(b1, b2):
    obw = max(b1[1], b2[1]) - min(b1[3], b2[3])
    obh = max(b1[0], b2[0]) - min(b1[2], b2[2])
    a1 = (b1[3] - b1[1]) * (b1[2] - b1[0])
    a2 = (b2[3] - b2[1]) * (b2[2] - b2[0])
    return (obw * obh) / a1, (obw * obh) / a2, a1, a2


def _check_overlap(b1, b2):
    from shapely.geometry import Point, Polygon

    poly1 = Polygon([(b1[1], b1[0]), (b1[3], b1[0]), (b1[3], b1[2]), (b1[1], b1[2])])
    poly2 = Polygon([(b2[1], b2[0]), (b2[3], b2[0]), (b2[3], b2[2]), (b2[1], b2[2])])
    p1, p2 = Point(b2[1], b2[0]), Point(b2[3], b2[2])
    p3, p4 = Point(b1[1], b1[0]), Point(b1[3], b1[2])
    if (p1.within(poly1) or p2.within(poly1) or p1.touches(poly1) or p2.touches(poly1)
            or p3.within(poly2) or p4.within(poly2) or p3.touches(poly2) or p4.touches(poly2)
            or p1.distance(p3) < 20 or p2.distance(p4) < 20):
        return _nms_alg(b1, b2)
    return None


def _drop(det, idx):
    det["rois"] = np.delete(det["rois"], idx, 0)
    det["class_ids"] = np.delete(det["class_ids"], idx, 0)
    det["scores"] = np.delete(det["scores"], idx, 0)
    det["masks"] = np.delete(det["masks"], idx, 2)


def _remove_overlaps(detections, coords_list, step_size, x_limits, y_limits):
    offsets = [(0, step_size), (0, -step_size), (step_size, 0), (-step_size, 0),
               (step_size, step_size), (step_size, -step_size),
               (-step_size, step_size), (-step_size, -step_size)]
    for i, (cy, cx) in enumerate(coords_list):
        neighbours = []
        for dy, dx in offsets:
            c = (cy + dy, cx + dx)
            if 0 <= c[0] <= x_limits and 0 <= c[1] <= y_limits and c in coords_list:
                neighbours.append(coords_list.index(c))
        if not all(n < len(detections) for n in neighbours):
            continue
        for j in neighbours:
            losers_i, losers_j = [], []
            for b1 in range(len(detections[i]["rois"])):
                for b2 in range(len(detections[j]["rois"])):
                    ov = _check_overlap(detections[i]["rois"][b1], detections[j]["rois"][b2])
                    if ov is not None and (ov[0] > 0.3 or ov[1] > 0.3):
                        if ov[2] > ov[3]:
                            losers_j.append(b2)
                        else:
                            losers_i.append(b1)
            for idx in sorted(set(losers_i), reverse=True):
                _drop(detections[i], idx)
            for idx in sorted(set(losers_j), reverse=True):
                _drop(detections[j], idx)


# --------------------------------------------------------------------------
# Segmentation
# --------------------------------------------------------------------------
def _round_up(x, base=PATCH):
    return PATCH if x < base else base * math.ceil(x / base)


def segment_image(gray, weights_path, progress=None):
    """Run Mask R-CNN over overlapping 512px patches.

    Returns (resized_image, boxes[N,4], mask_areas[N], full_masks_overlay or None-able info)
    where boxes are in resized-image coordinates (y1, x1, y2, x2).
    """
    from keras import backend as K
    from mrcnn.config import Config
    from mrcnn.model import MaskRCNN

    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.uint8)

    width = _round_up(gray.shape[1] * MAGNIFYING_FACTOR)
    height = _round_up(gray.shape[0] * MAGNIFYING_FACTOR)
    resized = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)

    step_size = PATCH // 2
    coords = [(i, j) for i in range(0, height, step_size) for j in range(0, width, step_size)]
    patches = [resized[i:i + PATCH, j:j + PATCH] for i, j in coords]
    patches = [p for p in patches if p.shape[0] == PATCH and p.shape[1] == PATCH]
    patches = [np.expand_dims(p, -1) for p in patches]
    stack = np.stack(patches, axis=0)
    coords = [c for c in coords if width - c[1] != step_size and height - c[0] != step_size]

    mean_pixel = float(np.mean(resized))

    class PredictionConfig(Config):
        NAME = "spherical_cfg"
        NUM_CLASSES = 2
        GPU_COUNT = 1
        IMAGES_PER_GPU = 1
        DETECTION_MIN_CONFIDENCE = 0.6
        IMAGE_CHANNEL_COUNT = 1
        MEAN_PIXEL = mean_pixel
        USE_MINI_MASK = False
        IMAGE_RESIZE_MODE = "crop"
        IMAGE_MIN_DIM = 512
        IMAGE_MAX_DIM = 512
        DETECTION_NMS_THRESHOLD = 0.3
        RPN_ANCHOR_SCALES = ANCHOR_SCALES
        RPN_TRAIN_ANCHORS_PER_IMAGE = 600
        RPN_ANCHOR_STRIDE = 1
        RPN_ANCHOR_RATIOS = [0.5, 1, 2]

    K.clear_session()
    model = MaskRCNN(mode="inference", model_dir="", config=PredictionConfig())
    model.load_weights(weights_path, by_name=True)

    detections = []
    n = stack.shape[0]
    for i in range(n):
        detections.append(model.detect(stack[i:i + 1])[0])
        if progress:
            progress((i + 1) / n)
    K.clear_session()

    # shift boxes into resized-image coordinates
    for i, det in enumerate(detections):
        y, x = coords[i]
        for b in range(len(det["rois"])):
            r = det["rois"][b]
            det["rois"][b] = [r[0] + y, r[1] + x, r[2] + y, r[3] + x]

    _remove_overlaps(detections, coords, step_size, resized.shape[0] - PATCH, resized.shape[1] - PATCH)

    boxes, areas, masks_full = [], [], []
    for i, det in enumerate(detections):
        y, x = coords[i]
        for b in range(len(det["rois"])):
            boxes.append(det["rois"][b])
            m = det["masks"][:, :, b] > 0
            areas.append(int(m.sum()))
            masks_full.append((y, x, m))
    boxes = np.array(boxes).reshape(-1, 4)
    return resized, boxes, areas, masks_full


def render_overlay(resized, boxes, masks_full, show_masks=True):
    rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    if show_masks and masks_full:
        layer = np.zeros_like(rgb)
        h, w = resized.shape
        for y, x, m in masks_full:
            sub = layer[y:y + PATCH, x:x + PATCH]
            sub[m[:sub.shape[0], :sub.shape[1]]] = (255, 140, 0)
        rgb = cv2.addWeighted(rgb, 1.0, layer, 0.4, 0)
    for i, (y1, x1, y2, x2) in enumerate(boxes):
        cv2.rectangle(rgb, (int(x1), int(y1)), (int(x2), int(y2)), (255, 170, 0), 2)
        cv2.putText(rgb, str(i), (int(x1) + 6, int(y1) + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    return rgb


# --------------------------------------------------------------------------
# Cell number regression
# --------------------------------------------------------------------------
def load_regression_model(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)  # only load models you trust


def estimate_cells(areas_by_well, morphology, tissue, model):
    """areas_by_well: {well_id: [area_px, ...]} -> (per_organoid_df, per_well_df)."""
    import statsmodels.api as sm

    rows = []
    for well, areas in areas_by_well.items():
        for i, a in enumerate(areas):
            rows.append({"Well_ID": well, "Organoid_ID": i, "Area (pixels)": a})
    df = pd.DataFrame(rows, columns=["Well_ID", "Organoid_ID", "Area (pixels)"])
    if df.empty:
        return df.assign(cell_number=[]), pd.DataFrame(columns=["Total_estimated_number_of_cells"])

    df["Sample type"] = 1 if tissue == "Tumour tissue" else 0
    df["Organoid Morphology"] = 1 if morphology == "Budded" else 0
    x = sm.add_constant(df[["Area (pixels)", "Sample type", "Organoid Morphology"]], has_constant="add")
    df["cell_number"] = [int(v) for v in np.round(model.predict(x))]
    wells = (df.groupby("Well_ID")["cell_number"].sum()
             .rename("Total_estimated_number_of_cells").to_frame())
    return df, wells

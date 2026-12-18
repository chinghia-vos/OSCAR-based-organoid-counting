import io
import os
import tempfile
import zipfile

import cv2
import numpy as np
import streamlit as st

import oscar_core as oc

st.set_page_config(page_title="OSCAR", page_icon="🧫", layout="wide")

st.title("OSCAR")
st.caption(
    "Organoid Segmentation and Cell Approximation using Regression — estimate the number of "
    "cells in an organoid culture well from a brightfield image. Original tool by L. Capitani "
    "and S. Burnell, Gallimore Godkin Lab, Cardiff University."
)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Organoid characteristics")
    morphology = st.selectbox("Morphology", ["Cystic", "Budded"], index=1)
    tissue = st.selectbox("Tissue of origin", ["Healthy tissue", "Tumour tissue"], index=1)
    st.caption("Budded and tumour-derived organoids tend to contain fewer cells.")

    st.header("Options")
    show_masks = st.checkbox("Show mask overlay", value=True)
    custom_model = st.file_uploader("Custom regression model (.sav, optional)", type=["sav"])
    if custom_model:
        st.warning("Only upload models you trust: .sav files are Python pickles.")

# ------------------------------------------------------------------ inputs
uploads = st.file_uploader(
    "Brightfield images", type=["tif", "tiff", "png", "jpg", "jpeg"], accept_multiple_files=True
)

stitch = st.checkbox("My images are overlapping tiles of each well and need stitching")
n_per_well, well_names = 1, []
if stitch:
    c1, c2 = st.columns(2)
    n_wells = c1.number_input("Wells imaged", 1, 50, 2)
    n_per_well = c2.number_input("Images per well", 1, 9, 6)
    names = st.text_input(
        "Well names, comma-separated, in acquisition order (letters, numbers, underscores)",
        placeholder="DMSO_24h,No_treatment_24h",
    )
    well_names = [n.strip() for n in names.split(",") if n.strip()]


def read_image(f):
    arr = np.frombuffer(f.getvalue(), np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read {f.name}")
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


if st.button("Quantify organoids", type="primary", disabled=not uploads):
    try:
        with st.status("Preparing model files…", expanded=False):
            weights_path, model_path = oc.ensure_assets(morphology)
            if custom_model:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".sav")
                tmp.write(custom_model.getvalue())
                tmp.close()
                model_path = tmp.name
            reg_model = oc.load_regression_model(model_path)

        # ---- build the list of (well_id, image) to analyse
        files = sorted(uploads, key=lambda f: f.name)
        jobs = []
        if stitch:
            groups = oc.split_list(files, int(n_wells))
            if len(well_names) != int(n_wells):
                st.error(f"Provide {int(n_wells)} well names (got {len(well_names)}).")
                st.stop()
            for name, grp in zip(well_names, groups):
                result = oc.stitch_well([read_image(f) for f in grp])
                if result is None:
                    st.warning(f"Stitching failed for {name} (insufficient overlap?). Skipped.")
                    continue
                jobs.append((name, result))
        else:
            for f in files:
                jobs.append((os.path.splitext(f.name)[0], read_image(f)))

        areas_by_well, overlays = {}, {}
        bar = st.progress(0.0, text="Segmenting…")
        for k, (well, img) in enumerate(jobs):
            def cb(p, k=k, well=well):
                bar.progress((k + p) / len(jobs), text=f"Segmenting {well} ({k + 1}/{len(jobs)})")

            resized, boxes, areas, masks = oc.segment_image(img, weights_path, cb)
            areas_by_well[well] = areas
            overlays[well] = oc.render_overlay(resized, boxes, masks, show_masks)
        bar.empty()

        per_org, per_well = oc.estimate_cells(areas_by_well, morphology, tissue, reg_model)
        st.session_state["results"] = (per_org, per_well, overlays)
    except Exception as e:  # surface errors in the UI
        st.exception(e)

# ------------------------------------------------------------------ results
if "results" in st.session_state:
    per_org, per_well, overlays = st.session_state["results"]
    st.subheader("Estimated cells per well")
    st.dataframe(per_well, use_container_width=True)

    st.subheader("Detected organoids")
    for well, img in overlays.items():
        with st.expander(well, expanded=len(overlays) == 1):
            st.image(img, use_column_width=True)

    with st.expander("Per-organoid table"):
        st.dataframe(per_org, use_container_width=True)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("cell_counts.csv", per_well.to_csv())
        z.writestr("organoid_area_estimates.csv", per_org.to_csv(index=False))
        for well, img in overlays.items():
            ok, png = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if ok:
                z.writestr(f"{well}_detected_output.png", png.tobytes())
    st.download_button("Download results (.zip)", buf.getvalue(), "oscar_results.zip", "application/zip")

---
title: OSCAR Organoid Counting
emoji: 🧫
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 8501
pinned: false
---

# OSCAR – Streamlit app

Streamlit version of **OSCAR** (Organoid Segmentation and Cell Approximation using
Regression), originally a Google Colab notebook by Lorenzo Capitani and Stephanie Burnell
(Gallimore Godkin Lab, Cardiff University). It segments organoids in brightfield images with
Mask R-CNN and estimates cell number per well with a regression model.

## Run

OSCAR depends on a legacy stack (Python 3.7, TensorFlow 2.2, Keras 2.3.1), so Docker is the
easiest route:

```bash
docker build -t oscar .
docker run -p 8501:8501 oscar
```

Then open http://localhost:8501.

On first run the app downloads the model weights and regression model from the
`oscar_analysis_pipline_bucket` Google Cloud Storage bucket (anonymous access first, then
application default credentials). Override with `OSCAR_BUCKET` / `OSCAR_CACHE` env vars.

## Notes

- Streamlit Community Cloud will not work (Python 3.7 and TF 2.2 cannot be installed there,
  and its RAM limit is too small). Deploy the Dockerfile on Hugging Face Spaces (Docker SDK;
  the YAML header above configures it), Cloud Run, Fly.io, etc.
- The notebook hard-coded `Cystic`/`Healthy` when building the regression inputs; this app
  uses the morphology and tissue type you select.
- Cell counts use the 1.5x-magnified, 512-padded image area, as in the notebook.
- Custom `.sav` regression models are pickles: only load ones you trust.
- Please cite the OSCAR paper when using this tool (citation to be added).

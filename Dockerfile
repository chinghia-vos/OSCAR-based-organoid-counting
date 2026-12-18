# OSCAR needs the legacy Mask-RCNN-TF2 stack (Python 3.7, TF 2.2, Keras 2.3.1),
# so the whole app runs in a Python 3.7 environment. Streamlit 1.23.1 is the last
# release that supports Python 3.7.
FROM python:3.7-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        git libgl1 libglib2.0-0 libgeos-dev build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && git clone --depth 1 https://github.com/ahmedfgad/Mask-RCNN-TF2 /tmp/mrcnn \
    && pip install --no-cache-dir --no-deps /tmp/mrcnn \
    && rm -rf /tmp/mrcnn

COPY . .

# Hugging Face Spaces runs containers as a non-root user, so keep every
# writable location (Streamlit config, model cache) under /tmp.
ENV HOME=/tmp \
    OSCAR_CACHE=/tmp/oscar \
    PORT=8501
EXPOSE 8501

# CORS/XSRF protection is disabled because Spaces serves the app inside an
# iframe, which otherwise breaks file uploads.
CMD streamlit run app.py --server.port=$PORT --server.address=0.0.0.0 \
    --server.enableCORS=false --server.enableXsrfProtection=false \
    --browser.gatherUsageStats=false

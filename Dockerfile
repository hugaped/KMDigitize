# KMDigitize — 100% Offline CPU Container for Interactive Review App & CLI
# Runs purely on ONNX Runtime + RapidOCR + PyMuPDF (no PyTorch or GPU required).

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/mpl_kmdig \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true

# Minimal runtime shared libraries for OpenCV/RapidOCR, PyMuPDF, ONNX Runtime, and healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy package metadata first and install third-party deps in a cached Docker layer
# so code-only edits to kmdigitize/ rebuild in seconds without re-downloading wheels!
COPY pyproject.toml README.md ./
RUN pip install --upgrade pip \
    && pip install --no-cache-dir \
        "setuptools>=68.0" \
        "wheel" \
        "numpy>=1.26" \
        "scipy>=1.11" \
        "matplotlib>=3.8" \
        "pillow>=10.0" \
        "pandas>=2.1" \
        "pydantic>=2.6" \
        "streamlit>=1.51,<2.0" \
        "plotly>=5.20,<7.0" \
        "onnxruntime>=1.18" \
        "rapidocr-onnxruntime>=1.3" \
        "pymupdf>=1.24"

# Copy application source and install package cleanly without re-resolving deps
COPY kmdigitize ./kmdigitize
COPY app.py ./
COPY .streamlit ./.streamlit
RUN pip install --no-cache-dir --no-deps --no-build-isolation .

# Create non-root user, mount point for ONNX weights, and pre-warm RapidOCR + Matplotlib caches
# so the container launches fast and works 100% air-gapped offline.
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/weights /tmp/mpl_kmdig \
    && chown -R appuser:appuser /app /tmp/mpl_kmdig

USER appuser

RUN python -c "from rapidocr_onnxruntime import RapidOCR; RapidOCR(); import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.figure()"

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Note: binds to 0.0.0.0 inside the container so host port forwarding works;
# map `-p 127.0.0.1:8501:8501` (as in docker-compose.yml) to keep access strictly localhost-only.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]

# PECEDEYMBRO — satu service: FastAPI + frontend statis + MODNet
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System deps untuk OpenCV headless + git (ensure_modnet meng-clone repo MODNet).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Requirements dulu, kode belakangan -> layer cache lebih efektif.
COPY requirements.txt ./

# Pasang torch CPU-only lebih dulu supaya requirements tidak menarik wheel CUDA.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install -r requirements.txt

# Kode aplikasi (notebook, src, backend, frontend, data/samples, dll.).
COPY . .

RUN mkdir -p models data/samples output \
    && useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# Server sehat bila /health merespons 200 (model boleh belum siap).
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]

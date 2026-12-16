# Hardened Python 3.11 CPU runtime image for Traffic Conflict Analysis
FROM python:3.11-slim

LABEL org.opencontainers.image.licenses="AGPL-3.0"
LABEL org.opencontainers.image.title="Traffic Conflict Analysis (CPU)" \
      org.opencontainers.image.description="Hardened CPU Python 3.11 runtime with ONNXRuntime, headless OpenCV, directional guidance, and Web Studio." \
      org.opencontainers.image.source="https://github.com/UsmanAnsari243/Traffic-Conflict-Analysis"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TCA_HOST=0.0.0.0 \
    TCA_LOG_FORMAT=json

# Minimal runtime shared libraries: ffmpeg for H.264 output, libglib2.0-0 for OpenCV, libgomp1 for LightGBM/ORT
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ffmpeg \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# "cpu" by default; override via --build-arg TORCH_INDEX=cu124 only if building on CUDA base
ARG TORCH_INDEX=cpu
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/${TORCH_INDEX}

COPY requirements.txt scripts/use_headless_opencv.py ./
RUN pip install --no-cache-dir -r requirements.txt && \
    python use_headless_opencv.py && \
    rm -f use_headless_opencv.py

# .dockerignore excludes models/**, outputs/**, data/raw/videos/, secrets, and local DBs
COPY . .
RUN python scripts/export_dashboard_data.py

# Run as an unprivileged user; mounted volumes (models/data/outputs) must be readable/writable by uid 10001
RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app

EXPOSE 8000

# Liveness probe returns 200 once the HTTP server is accepting requests; /readyz checks mounted models
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import json,sys,urllib.request as u; sys.exit(0 if json.load(u.urlopen('http://127.0.0.1:8000/livez', timeout=4)).get('status') == 'alive' else 1)"

CMD ["python", "src/traffic_conflict/server/api_server.py", "8000"]

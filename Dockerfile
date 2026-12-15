# Lightweight Python 3.11 container for Traffic Conflict Analysis
FROM python:3.11-slim
LABEL org.opencontainers.image.licenses="AGPL-3.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# The headless OpenCV build needs only these shared libraries; ffmpeg is for the H.264 output
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ffmpeg \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# "cpu" or a CUDA tag such as "cu128"; the default build is CPU-only
ARG TORCH_INDEX=cpu
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/${TORCH_INDEX}

COPY requirements.txt scripts/use_headless_opencv.py ./
RUN pip install --no-cache-dir -r requirements.txt && python use_headless_opencv.py

COPY . .
RUN python scripts/export_dashboard_data.py

# Run as an ordinary user: uploads and results are written under /app, which that user owns
RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app

# The server listens on every interface inside the container (reachable through the published port)
# and therefore refuses to start unless TCA_API_TOKEN (at least 32 characters) is set.
ENV TCA_HOST=0.0.0.0
EXPOSE 8000

# Healthy only when the server answers and the weights and risk model it needs are present
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import json,sys,urllib.request as u; sys.exit(0 if json.load(u.urlopen('http://127.0.0.1:8000/health', timeout=4)).get('ready') else 1)"

CMD ["python", "src/traffic_conflict/server/api_server.py", "8000"]

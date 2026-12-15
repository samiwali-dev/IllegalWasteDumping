# Wastewatch v4 (رصد المخلفات): API + website in one container.
# Build from the PROJECT ROOT (needs ../datasets mounted at run time, see docker-compose.yml):
#   docker build -f wastewatch/Dockerfile -t wastewatch:cpu .
#   docker build -f wastewatch/Dockerfile --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128 -t wastewatch:gpu .
# Build the website first:  cd wastewatch/web && node node_modules/expo/bin/cli export -p web
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics WASTEWATCH_DATA=/data \n    WASTEWATCH_HOME=/app/wastewatch/runtime

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 git \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install torch torchvision --index-url ${TORCH_INDEX}

COPY third_party/movinet_pytorch-0.2.2-py3-none-any.whl third_party/
COPY wastewatch/requirements.txt wastewatch/
RUN sed -i '/pytest\|httpx/d' wastewatch/requirements.txt && cd wastewatch && pip install -r requirements.txt

# Runtime files only (.dockerignore is an allow-list).
COPY wastewatch/backend wastewatch/backend
COPY wastewatch/algorithms wastewatch/algorithms
COPY wastewatch/reports wastewatch/reports
COPY wastewatch/web/dist wastewatch/web/dist
COPY wastewatch/web/label wastewatch/web/label

RUN useradd --create-home --uid 10001 app && mkdir -p wastewatch/runtime /tmp/ultralytics \
 && chown -R app:app wastewatch/runtime /tmp/ultralytics
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
CMD ["python", "-m", "uvicorn", "wastewatch.api.app:app", "--app-dir", "wastewatch/backend", \
     "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]

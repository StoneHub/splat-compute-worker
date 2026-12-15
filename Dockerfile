FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip git ca-certificates curl \
    libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

RUN useradd --uid 10001 --create-home --shell /bin/bash worker && \
    mkdir -p /app /workspace/splats-worker && \
    chown -R worker:worker /app /workspace/splats-worker

WORKDIR /app
COPY --chown=worker:worker pyproject.toml README.md LICENSE ./
COPY --chown=worker:worker src ./src

RUN pip install --upgrade pip && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 && \
    pip install --no-cache-dir -e ".[cuda]"

USER worker

EXPOSE 8765
VOLUME ["/workspace/splats-worker"]

ENTRYPOINT ["splat-compute-worker"]
CMD ["--host", "0.0.0.0", "--port", "8765", "--data-dir", "/workspace/splats-worker"]

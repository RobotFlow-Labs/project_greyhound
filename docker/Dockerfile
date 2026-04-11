# GREYHOUND runtime image — YOLO26 + ZoomDet inference service.
# Base image matches the Wave-10 CUDA 12.8 / PyTorch 2.6 contract.
FROM anima-base:wave10

WORKDIR /app

# Install dependencies first so re-builds cache cleanly.
COPY pyproject.toml /app/pyproject.toml
RUN uv pip install --system \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu128 && \
    uv pip install --system \
    ultralytics numpy opencv-python-headless \
    pydantic pydantic-settings typing-extensions \
    fastapi "uvicorn[standard]"

# Source tree.
COPY src /app/src
COPY configs /app/configs
COPY scripts /app/scripts

# Install the package itself (no-deps to respect the pinned set above).
RUN uv pip install --system --no-deps -e .

ENV ANIMA_BACKEND=cuda \
    ANIMA_CONFIG=/app/configs/default.toml \
    PYTHONPATH=/app/src

# Health check hits the FastAPI /health endpoint without touching weights.
# Uses Python's stdlib so the base image doesn't need curl.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status==200 else 1)" \
    || exit 1

EXPOSE 8000

CMD ["python", "-m", "anima_greyhound.serve", "--host", "0.0.0.0", "--port", "8000"]

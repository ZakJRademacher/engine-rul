# Serving image: ONNX Runtime + FastAPI only (no PyTorch, no pandas).
# Build: docker build -t engine-rul .
# Run:   docker run -p 8000:8000 engine-rul   ->  http://localhost:8000/docs
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project

COPY src ./src
COPY artifacts ./artifacts
RUN uv sync --frozen --no-default-groups --no-editable

ENV PATH="/app/.venv/bin:$PATH" ENGINE_RUL_ARTIFACTS=/app/artifacts
USER nobody
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "engine_rul.service:app", "--host", "0.0.0.0", "--port", "8000"]

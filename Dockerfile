FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci --no-audit
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /lumen/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --locked --no-cache --no-install-project
COPY scripts/models.sh /lumen/scripts/models.sh
RUN bash ../scripts/models.sh
COPY backend/app app
COPY backend/docker_app.py ./
COPY --from=web /web/dist /lumen/web
RUN useradd --create-home lumen && mkdir /workspace && chown lumen /workspace
ENV DATABASE_URL=sqlite:////workspace/lumen.db DOCUMENT_DIRECTORY=/workspace/docs CHROMA_DIRECTORY=/workspace/chroma LLM_PROVIDER=retrieval CLOUD_PROCESSING_ENABLED=false
USER lumen
VOLUME /workspace
EXPOSE 8000
CMD [".venv/bin/uvicorn", "docker_app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

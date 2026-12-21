# The app image for remote mode (docker-compose.remote.yml). Local mode needs
# no image: it runs from the checkout with `python -m uv run agent`.

# 1. The web UI.
FROM node:24-slim AS ui
WORKDIR /ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci
COPY ui/ ./
RUN npm run build

# 2. The app, with the exact dependency versions of uv.lock.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
# The Docker client only: shell commands run in sandbox containers that the
# host's Docker starts (the socket is mounted by the compose file).
COPY --from=docker:29-cli /usr/local/bin/docker /usr/local/bin/docker
# git keeps the snapshot repository that rewind and fork read.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PYDANTIC_AI_NO_BANNER=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY app/ app/
COPY evals/ evals/
COPY config/ config/
COPY sandbox/ sandbox/
COPY policy.yaml ./
RUN uv sync --frozen --no-dev
COPY --from=ui /ui/dist ui/dist

EXPOSE 8787
# No .env file inside the image: every setting comes from the compose file.
CMD ["uv", "run", "--no-sync", "agent", "--deploy", "remote", "--port", "8787", "--env-file", "/dev/null"]

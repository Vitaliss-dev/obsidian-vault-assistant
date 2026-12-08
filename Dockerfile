FROM python:3.12-slim-bookworm AS base

FROM base AS builder

COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache

FROM base

ARG BOT_UID=10001
ARG BOT_GID=10001
WORKDIR /app
RUN install -d -o "${BOT_UID}" -g "${BOT_GID}" /home/idea-bot

COPY --from=builder /app/.venv /app/.venv
COPY idea_bot ./idea_bot

ENV PATH="/app/.venv/bin:${PATH}" \
    HOME=/home/idea-bot \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER ${BOT_UID}:${BOT_GID}
CMD ["python", "-m", "idea_bot"]

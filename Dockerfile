FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.11 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first: this layer is rebuilt only when the lock file changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --locked

# matplotlib wants a writable config dir for its font cache; the user has no home.
ENV MPLCONFIGDIR=/app/.matplotlib
RUN useradd --system --no-create-home tracker && mkdir -p "$MPLCONFIGDIR" && chown tracker "$MPLCONFIGDIR"
USER tracker
# The font cache is built once here, not on the first /отчёт of every pod.
RUN /app/.venv/bin/python -c "import matplotlib.font_manager"
CMD ["/app/.venv/bin/python", "-m", "expense_tracker"]

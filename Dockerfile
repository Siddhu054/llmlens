FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/hf LLMLENS_ROOT=/app
COPY pyproject.toml ./
# Dependencies first, with a placeholder package, so code changes do not reinstall them.
RUN mkdir -p src/llmlens && touch src/llmlens/__init__.py \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -e ".[embeddings]"
COPY src ./src
COPY config ./config
COPY prompts ./prompts
COPY evals ./evals
COPY migrations ./migrations
COPY tools ./tools
COPY alembic.ini ./
RUN useradd -m app && mkdir -p /hf data && chown -R app /hf /app
USER app

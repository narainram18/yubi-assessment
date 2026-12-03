FROM python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements-test.lock /app/requirements-test.lock
RUN pip install --no-cache-dir --require-hashes --no-deps -r /app/requirements-test.lock

COPY config /app/config
COPY data /app/data
COPY src /app/src
COPY ui /app/ui
COPY benchmarks /app/benchmarks
COPY tests /app/tests
COPY pyproject.toml README.md SUBMISSION.md YUBI_PLAN.md /app/

CMD ["python", "-m", "pytest", "-m", "not oracle_live and not slow"]

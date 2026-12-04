FROM python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HYPOTHESIS_STORAGE_DIRECTORY=/tmp/.hypothesis

RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --home-dir /app --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY requirements-test.lock /app/requirements-test.lock
RUN pip install --no-cache-dir --require-hashes --no-deps -r /app/requirements-test.lock

COPY --chown=appuser:appgroup config /app/config
COPY --chown=appuser:appgroup data /app/data
COPY --chown=appuser:appgroup src /app/src
COPY --chown=appuser:appgroup ui /app/ui
COPY --chown=appuser:appgroup tests /app/tests
COPY --chown=appuser:appgroup benchmarks/__init__.py benchmarks/run_bench.py /app/benchmarks/
COPY --chown=appuser:appgroup pyproject.toml README.md /app/

USER appuser

CMD ["sh", "-c", "python -m pytest -m 'container and not oracle_live and not slow' -o cache_dir=/tmp/.pytest_cache && python -m yubiprice.cli demo && python benchmarks/run_bench.py --quick --no-raw --output-dir /tmp/bench_quick && python -m yubiprice.elasticity --demo"]

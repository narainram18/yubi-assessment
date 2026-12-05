FROM python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HYPOTHESIS_STORAGE_DIRECTORY=/tmp/.hypothesis

RUN groupadd --system mulya \
    && useradd --system --gid mulya --home-dir /app --shell /usr/sbin/nologin mulya

WORKDIR /app

COPY requirements-test.lock /app/requirements-test.lock
RUN pip install --no-cache-dir --require-hashes --no-deps -r /app/requirements-test.lock

COPY --chown=mulya:mulya config /app/config
COPY --chown=mulya:mulya data /app/data
COPY --chown=mulya:mulya src /app/src
COPY --chown=mulya:mulya ui /app/ui
COPY --chown=mulya:mulya tests /app/tests
COPY --chown=mulya:mulya benchmarks/__init__.py benchmarks/run_bench.py /app/benchmarks/
COPY --chown=mulya:mulya pyproject.toml README.md /app/

USER mulya

CMD ["sh", "-c", "python -m pytest -m 'container and not oracle_live and not slow' -o cache_dir=/tmp/.pytest_cache && python -m mulya.cli demo && python benchmarks/run_bench.py --quick --no-raw --output-dir /tmp/bench_quick && python -m mulya.elasticity --demo"]

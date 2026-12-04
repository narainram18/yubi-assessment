.PHONY: run test test-all bench lint wordcount

ifeq ($(OS),Windows_NT)
  PY := $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,python)
else
  PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
endif

run:
	docker build -t yubiprice:latest .
	docker run --rm yubiprice:latest

test:
	$(PY) -m pytest -m "not slow"

test-all:
	$(PY) -m pytest

bench:
	$(PY) benchmarks/run_bench.py

lint:
	$(PY) -m ruff check src tests scripts benchmarks
	$(PY) -m mypy src benchmarks

wordcount:
	$(PY) -c "from pathlib import Path; w = len(Path('SUBMISSION.md').read_text(encoding='utf-8').split()); print(f'SUBMISSION.md word count: {w}/780'); raise SystemExit(1 if w > 780 else 0)"

.PHONY: run test test-all bench lint wordcount serve serve-local cli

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

serve:
	docker build -t yubiprice:latest .
	docker run --rm -p 127.0.0.1:8000:8000 yubiprice:latest uvicorn yubiprice.api:app --host 0.0.0.0 --port 8000

serve-local:
	$(PY) -m uvicorn --app-dir src yubiprice.api:app --host 127.0.0.1 --port 8000

cli:
	$(PY) -c "import sys; sys.path.insert(0, 'src'); from yubiprice.cli import main; raise SystemExit(main(sys.argv[1:]))" $(ARGS)

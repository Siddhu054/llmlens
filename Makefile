PY ?= python
.PHONY: setup up down seed test lint eval eval-smoke calibrate bench bench-record simulate load-smoke report
setup:
	$(PY) -m pip install -e ".[embeddings,local,evals,dev]"
up:
	docker compose up -d --build
down:
	docker compose down
seed:
	$(PY) -m llmlens.cli simulate --seed-demo
test:
	$(PY) -m pytest
lint:
	$(PY) -m ruff check src tests tools
	$(PY) -m mypy src
eval:
	$(PY) -m llmlens.cli eval run
eval-smoke:
	EMBEDDER=bge $(PY) -m llmlens.cli eval smoke
calibrate:
	$(PY) -m llmlens.cli calibrate-judge
bench-record:
	$(PY) -m llmlens.cli bench record
bench:
	EMBEDDER=bge $(PY) -m llmlens.cli bench run
simulate:
	$(PY) -m llmlens.cli simulate --report
load-smoke:
	$(PY) tools/load_test.py --assert-p95-ms 60
report:
	$(PY) tools/make_readme_tables.py

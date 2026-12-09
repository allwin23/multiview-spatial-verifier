.PHONY: test lint bench api docker-build

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

test:
	$(PYTEST) -v

bench:
	PYTHONPATH=src:scripts $(PYTHON) scripts/run_benchmark.py --num-scenes 24 --epochs 12 --batch-size 4 --lr 5e-4

api:
	.venv/bin/uvicorn mv_verifier.api:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t multiview-spatial-verifier:latest .

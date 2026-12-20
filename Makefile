.PHONY: install prepare train train-constrained train-unconstrained monitor api test lint docker-build docker-run

PYTHON ?= .venv/bin/python

install:
	$(PYTHON) -m pip install -e ".[dev]"

prepare:
	$(PYTHON) -m src.prepare

train:
	$(PYTHON) -m src.train --track all

train-constrained:
	$(PYTHON) -m src.train --track constrained

train-unconstrained:
	$(PYTHON) -m src.train --track unconstrained

monitor:
	$(PYTHON) -m src.monitor

api:
	$(PYTHON) -m uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

test:
	$(PYTHON) -m pytest -v

lint:
	$(PYTHON) -m ruff check src tests

docker-build:
	docker build -t credit-risk-api:latest .

docker-run:
	docker run -p 8000:8000 credit-risk-api:latest

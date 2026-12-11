.PHONY: install train api test lint docker-build docker-run

install:
	pip install -e ".[dev]"

train:
	python -m src.train

monitor:
	python -m src.monitor

api:
	uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest -v

lint:
	ruff check src tests

docker-build:
	docker build -t credit-risk-api:latest .

docker-run:
	docker run -p 8000:8000 credit-risk-api:latest

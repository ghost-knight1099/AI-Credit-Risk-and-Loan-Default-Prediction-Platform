.PHONY: install ingest train test lint migrate compose
install:
	python -m pip install -r requirements.txt
	python -m pip install --no-deps -e .
ingest:
	python -m credit_risk.data.ingest
train:
	python -m credit_risk.modeling.train --config configs/training.yaml
test:
	python -m pytest -q
lint:
	python -m ruff check .
migrate:
	python -m alembic upgrade head
compose:
	docker compose up --build

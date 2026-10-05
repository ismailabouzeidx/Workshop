WORKSHOP_PYTHON ?= .venv/bin/python

.PHONY: dev test lint build
dev:
	./scripts/dev.sh

test:
	$(WORKSHOP_PYTHON) -m pytest -q

lint:
	$(WORKSHOP_PYTHON) -m ruff check backend
	npm run lint

build:
	npm run build

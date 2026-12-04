WORKSHOP_PYTHON ?= .venv/bin/python

.PHONY: dev run install-desktop test lint gate
dev run:
	./workshop

install-desktop:
	$(WORKSHOP_PYTHON) scripts/install-desktop.py

test:
	$(WORKSHOP_PYTHON) -m pytest -q

gate:
	PYTHONPATH=backend $(WORKSHOP_PYTHON) -m workshop.benchmark gate

lint:
	$(WORKSHOP_PYTHON) -m ruff check backend scripts
	$(WORKSHOP_PYTHON) -m ruff format --check backend scripts

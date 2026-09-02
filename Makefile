.PHONY: dev test test-python test-ui build

dev:
	./scripts/dev.sh

test: test-python test-ui

test-python:
	PYTHONPATH=backend python3 -m pytest

test-ui:
	npm test

build:
	npm run build

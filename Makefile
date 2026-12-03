check:
	python3 -m ruff check src tests tools
	python3 -m mypy src/mbft
	PYTHONPATH=src python3 -m pytest -q

.PHONY: check

# megabit-finetune production gate. CPU-only, offline, no GPU/network/download.
# `make check` runs on a low-resource machine. No paid service. No retraining.
PYTHON ?= python3

check:
	$(PYTHON) -m ruff check src tests tools
	$(PYTHON) -m mypy src/mbft
	PYTHONPATH=src $(PYTHON) -m pytest -q -m "not heavy and not gpu" -rs
	PYTHONPATH=src $(PYTHON) -m mbft.cli fixtures verify
	PYTHONPATH=src $(PYTHON) -m mbft.cli fixtures lint
	$(PYTHON) tools/check_docs.py

.PHONY: check

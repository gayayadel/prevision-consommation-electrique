PY ?= python

.PHONY: install data backtest all test lint

install:
	$(PY) -m pip install -e ".[dev]"

data:        ## consommation RTE + températures Open-Meteo (cache dans data/raw)
	$(PY) -m conso_elec.ingest

backtest:    ## backtest 2024-2026, écrit reports/metrics.json et les figures
	$(PY) -m conso_elec.backtest

all: data backtest

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests && ruff format --check src tests

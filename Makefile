PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
EXTRAS := dl,trees,tuning,xai,formats,llm,orchestration,web,telemetry,dev
export START_PROFILE = airgapped
export START_DEVICE = cpu
export START_DISABLE_MPS = 1
export OMP_NUM_THREADS = 1
export KMP_DUPLICATE_LIB_OK = TRUE

.PHONY: help demo test lint study web
help:
	@echo "make demo   two models, one leak, one edited record (about 5 seconds after the install)"
	@echo "make test   the offline test suite"
	@echo "make lint   style, dependency and type checks"
	@echo "make study  repeat the measurements in docs/results/detection.json"
	@echo "make web    the browser workbench on http://127.0.0.1:4173 (needs Node 20)"

$(BIN)/.base: pyproject.toml
	@$(PYTHON) -c "import sys; sys.exit(sys.version_info < (3, 12) and 'Python 3.12 or newer is needed, for example: make demo PYTHON=python3.12')"
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -q -e . -c constraints.txt
	@touch $@

$(BIN)/.full: $(BIN)/.base
	$(BIN)/pip install -q -e ".[$(EXTRAS)]" -c constraints.txt
	@touch $@

demo: $(BIN)/.base
	@$(BIN)/start demo

test: $(BIN)/.full
	$(BIN)/python -m pytest -q -m "not integration and not platform and not release and not network and not slow"

lint: $(BIN)/.full
	$(BIN)/ruff check src tests scripts
	$(BIN)/python scripts/sync_requirements.py --check
	$(BIN)/mypy --follow-imports=silent src/start/demo.py src/start/evidence src/start/attestation src/start/risk src/start/core src/start/agents/legacy_governance.py

study: $(BIN)/.full
	$(BIN)/python scripts/detection_study.py

web:
	cd webapp && npm ci && npm run dev

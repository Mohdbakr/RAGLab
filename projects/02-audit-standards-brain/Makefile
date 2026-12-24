#################################################################################
# GLOBALS
#################################################################################

PROJECT_NAME = Audit Standards Brain
PYTHON_VERSION = 3.14
PYTHON_INTERPRETER = python

SRC_DIRS := src tests

RUFF := uv run ruff
MYPY := uv run mypy
PYTEST := uv run pytest

#################################################################################
# ENVIRONMENT
#################################################################################

## Install Python dependencies
.PHONY: install
install:
	uv sync

## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	uv venv --python $(PYTHON_VERSION)
	@echo ">>> New uv virtual environment created."
	@echo ">>> Windows: .\\.venv\\Scripts\\activate"
	@echo ">>> Unix/macOS: source .venv/bin/activate"

#################################################################################
# DEVELOPMENT
#################################################################################

## Delete compiled files and caches
.PHONY: clean
clean:
	@echo "Cleaning caches and compiled files..."
	rm -rf .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete

## Check code style and linting
.PHONY: lint
lint:
	$(RUFF) format --check $(SRC_DIRS)
	$(RUFF) check $(SRC_DIRS)

## Format source code
.PHONY: format
format:
	$(RUFF) check --select I --fix $(SRC_DIRS)
	$(RUFF) format $(SRC_DIRS)

## Type-check with mypy
.PHONY: typecheck
typecheck:
	$(MYPY) src

## Run tests
.PHONY: test
test:
	$(PYTEST) -v

## Run tests with coverage report
.PHONY: test-cov
test-cov:
	$(PYTEST) -v --cov=auditbrain --cov-report=term-missing

## Run full quality gate (lint + typecheck + tests)
.PHONY: check
check: lint typecheck test

## Run CI pipeline
.PHONY: ci
ci: clean check

#################################################################################
# APPLICATION
#################################################################################

LIBRARY ?= library

## Load new, changed and removed documents into the index (LIBRARY=sample to try it)
.PHONY: sync
sync:
	uv run auditbrain sync --library $(LIBRARY)

## Ask a question (make ask QUESTION="...")
.PHONY: ask
ask:
	uv run auditbrain ask "$(QUESTION)" --library $(LIBRARY)

## Search only, no LLM (make search QUESTION="...")
.PHONY: search
search:
	uv run auditbrain search "$(QUESTION)" --library $(LIBRARY)

## Score the library's question set (questions.yaml)
.PHONY: eval
eval:
	uv run auditbrain eval --library $(LIBRARY)

#################################################################################
# SELF DOCUMENTING COMMANDS
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "$${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)

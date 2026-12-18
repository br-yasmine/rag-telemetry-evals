# Shortcuts. Each target also works as a plain `ragdocs ...` command.
PYTHON ?= venv/bin/python
CONFIG ?= configs/baseline.yaml
Q ?= How do I fill missing values in a DataFrame?

.PHONY: help setup download build ask chat search info test clean-index

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

setup:           ## create venv and install pinned dependencies
	python3 -m venv venv
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

download:        ## download the pinned HTML docs into data/raw/
	$(PYTHON) -m ragdocs download -c $(CONFIG)

build:           ## download (if needed) + parse + chunk + embed + index
	$(PYTHON) -m ragdocs build -c $(CONFIG)

ask:             ## answer one question:  make ask Q="..."
	$(PYTHON) -m ragdocs ask "$(Q)" -c $(CONFIG)

chat:            ## interactive questions
	$(PYTHON) -m ragdocs chat -c $(CONFIG)

search:          ## retrieval only, no LLM:  make search Q="..."
	$(PYTHON) -m ragdocs search "$(Q)" -c $(CONFIG)

info:            ## what the current index contains
	$(PYTHON) -m ragdocs info -c $(CONFIG)

test:            ## run the unit tests
	$(PYTHON) -m pytest

clean-index:     ## delete built indexes (raw docs are kept)
	rm -rf data/index

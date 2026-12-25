# Shortcuts. Each target also works as a plain `ragdocs ...` command.
PYTHON ?= venv/bin/python
CONFIG ?= configs/baseline.yaml
Q ?= How do I fill missing values in a DataFrame?

.PHONY: help setup download build ask chat search info label eval eval-check eval-answers errors compare test clean-index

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

label:           ## write and label evaluation questions interactively
	$(PYTHON) -m ragdocs label -c $(CONFIG)

eval-check:      ## validate data/eval_questions.json (no retrieval)
	$(PYTHON) -m ragdocs eval --check -c $(CONFIG)

eval:            ## retrieval metrics on the eval set, logged to results/:  make eval NOTE="..."
	$(PYTHON) -m ragdocs eval -c $(CONFIG) --note "$(NOTE)"

eval-answers:    ## metrics + refusal/citation rates (runs the LLM, a few minutes)
	$(PYTHON) -m ragdocs eval --answers -c $(CONFIG) --note "$(NOTE)"

errors:          ## explain each retrieval failure and confirm its cause
	$(PYTHON) -m ragdocs errors --confirm -c $(CONFIG)

compare:         ## compare the logged Phase 3 experiments with the baseline
	$(PYTHON) -m ragdocs compare baseline clean_parsing chunk_512 chunk_1024 section_aware

test:            ## run the unit tests
	$(PYTHON) -m pytest

clean-index:     ## delete built indexes (raw docs are kept)
	rm -rf data/index

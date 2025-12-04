PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: install notebook clean

install:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt

notebook:
	$(BIN)/jupyter lab

clean:
	rm -rf $(VENV)

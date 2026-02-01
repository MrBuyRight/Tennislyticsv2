.PHONY: setup update predict signals optimizer features trainer

VENV_BIN = .venv/bin
PY = $(VENV_BIN)/python

setup:
	$(PY) main.py setup

update:
	$(PY) main.py update

predict:
	$(PY) main.py predict

signals:
	$(PY) main.py signals

features:
	$(PY) -m tennislytics.features --incremental

trainer:
	$(PY) -m tennislytics.trainer

optimizer:
	$(PY) -m tennislytics.optimizer

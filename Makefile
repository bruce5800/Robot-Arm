PYTHON ?= .venv/bin/python
.DEFAULT_GOAL := test
.PHONY: test build
test:
	$(PYTHON) scripts/run_tests.py
build:
	npm --prefix apps/teacher_playground run build
	npm --prefix apps/student_playground run build

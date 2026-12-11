PYTHON ?= .venv/bin/python
.DEFAULT_GOAL := check
.PHONY: check test build
check:
	$(PYTHON) scripts/check_repo.py
test:
	$(PYTHON) scripts/run_tests.py
build:
	npm --prefix apps/teacher_playground run build
	npm --prefix apps/student_playground run build

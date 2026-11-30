.PHONY: install lint test coverage pretrain research serve check

install:
	pip install -e ".[all]"

lint:
	ruff check .

test:
	pytest

coverage:
	pytest --cov=tabulamind --cov-report=term-missing

pretrain:
	python scripts/pretrain.py --steps 5000

research:
	python scripts/run_research.py

serve:
	uvicorn tabulamind.serve:app --reload

check: lint test

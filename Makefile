.RECIPEPREFIX = >
check: lint types layers test secrets
lint:
> ruff check src tests
> python scripts/check_file_lengths.py
types:
> mypy src
layers:
> lint-imports
test:
> pytest -q
secrets:
> bash scripts/no_secrets.sh
smoke-eval:
> python -m legallens.evaluation.run --suite smoke --replay

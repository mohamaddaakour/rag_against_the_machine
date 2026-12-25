ARGS ?=

.PHONY: install run clean lint lint-strict index search serve

install:
	uv sync

run:
	uv run python -m src $(ARGS)

lint:
	uv run flake8 .
	uv run mypy . $(MYPY_FLAGS)

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

index:
	uv run python -m src index --max_chunk_size $(or $(SIZE),2000)

search:
	uv run python -m src search "$(Q)" --k $(or $(K),5)

serve:
	uv run python -m src serve --port $(or $(PORT),8000)

clean:
	uv run python -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__') if '.venv' not in p.parts and 'data' not in p.parts]"
	uv run python -c "import shutil; [shutil.rmtree(d, ignore_errors=True) for d in ('.mypy_cache', '.pytest_cache', '.ruff_cache')]"
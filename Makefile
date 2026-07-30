.PHONY: help setup run config transcribe history test lint format typecheck clean data

PYTHON ?= python
# Default file for `make transcribe FILE=...`
FILE     ?=

help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"; printf "Usage: make \033[36m<target>\033[0m\n\n"} \
	     /^[a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

setup: ## Check ffmpeg, sync deps with uv, ensure .env exists
	@command -v ffmpeg >/dev/null 2>&1 || { \
		echo "\033[31mffmpeg not found.\033[0m Install it first:"; \
		echo "  macOS:  brew install ffmpeg"; \
		echo "  Ubuntu: sudo apt install ffmpeg"; exit 1; }
	@command -v uv >/dev/null 2>&1 || { \
		echo "\033[31muv not found.\033[0m Install: https://docs.astral.sh/uv/"; exit 1; }
	@if [ ! -f .env ]; then \
		cp .env.example .env; \
		echo "\033[32mCreated .env from .env.example\033[0m — edit it and add your GROQ_API_KEY."; fi
	uv sync --extra dev
	@echo "\n\033[32mSetup complete.\033[0m Run \`make run\` to start the UI."

run: ## Launch the Streamlit UI
	uv run droid-pin ui

config: ## Print effective configuration (paths, presets, no secrets)
	uv run droid-pin config

transcribe: ## Transcribe a file: make transcribe FILE=path.mp3 [FMT=srt]
	@if [ -z "$(FILE)" ]; then echo "Usage: make transcribe FILE=path/to/file [FMT=txt|srt|vtt|json]"; exit 1; fi
	uv run droid-pin transcribe "$(FILE)" -f $(or $(FMT),txt)

history: ## List recent transcriptions
	uv run droid-pin history

data: ## Show where data is stored
	@uv run droid-pin config | grep -E "data root|db |tmp |exports"

test: ## Run the test suite
	uv run pytest

lint: ## Lint with ruff
	uv run ruff check .

format: ## Format with ruff
	uv run ruff format .

typecheck: ## Type-check with ruff (pyupgrade/basic checks)
	uv run ruff check --select UP,B,F .

clean: ## Remove build/test caches and the tmp scratch dir (keeps the DB)
	rm -rf .ruff_cache .pytest_cache
	rm -rf $(shell uv run python -c "from droid_pin.config import settings; print(settings.storage.tmp_dir)" 2>/dev/null) || true

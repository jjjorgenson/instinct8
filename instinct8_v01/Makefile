.PHONY: install install-dev install-all build test lint format clean eval-quick eval-rigorous help

# Default target
help:
	@echo "Instinct8 SFHM - Available commands:"
	@echo ""
	@echo "  Installation:"
	@echo "    make install        Install core package"
	@echo "    make install-dev    Install with dev dependencies"
	@echo "    make install-all    Install with all dependencies"
	@echo "    make build-rust     Build Rust backend (requires Rust toolchain)"
	@echo ""
	@echo "  Development:"
	@echo "    make test           Run test suite"
	@echo "    make lint           Run linter (ruff)"
	@echo "    make format         Format code (ruff)"
	@echo "    make typecheck      Run type checker (mypy)"
	@echo ""
	@echo "  Evaluation:"
	@echo "    make eval-quick     Quick evaluation (~2 min)"
	@echo "    make eval-compare   Compare strategies (~15 min)"
	@echo "    make eval-rigorous  Full benchmark (~1 hr)"
	@echo ""
	@echo "  Utilities:"
	@echo "    make clean          Clean build artifacts"
	@echo "    make docs           Build documentation"

# Installation
install:
	pip install -e sfhm-core
	pip install -e sfhm-py
	pip install -e .

install-dev:
	pip install -e ".[dev]"
	pip install -e sfhm-core
	pip install -e sfhm-py

install-all:
	pip install -e ".[all]"
	pip install -e sfhm-core
	pip install -e sfhm-py

build-rust:
	cd sfhm-rs && maturin develop --release

# Development
test:
	pytest tests/ -v

test-quick:
	pytest tests/ -v -x --tb=short

lint:
	ruff check .

format:
	ruff format .

typecheck:
	mypy sfhm-core/src sfhm-py/src evaluation/src

# Evaluation
eval-quick:
	python -m evaluation.harness \
		--strategy k_sfhm \
		--template templates/research-synthesis-001.json \
		--trials 3 \
		--output results/quick_eval.json

eval-compare:
	python scripts/run_comparison.py \
		--strategies k_sfhm,a_codex,b_naive \
		--templates templates/ \
		--output results/comparison.json

eval-rigorous:
	python scripts/run_comprehensive_eval.py \
		--strategies k_sfhm \
		--datasets hierarchical,coding,templates \
		--runs 5 \
		--output results/rigorous_eval.json

# Utilities
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf __pycache__/
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

docs:
	@echo "Documentation build not yet configured"

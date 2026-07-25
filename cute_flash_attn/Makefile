# CuTe Flash Attention — Makefile
# ============================================================================

.PHONY: all build clean benchmark prefill decode accuracy report profile help

# Build configuration
CUTLASS_PATH ?= $(shell echo $$CUTLASS_PATH)
PYTHON ?= python3

# Colors
GREEN  := \033[0;32m
YELLOW := \033[0;33m
BLUE   := \033[0;34m
NC     := \033[0m

##@ Build
all: build

build: ## Build the CuTe Flash Attention PyTorch extension
	@echo "$(GREEN)[BUILD] Compiling CuTe Flash Attention...$(NC)"
	@if [ -z "$(CUTLASS_PATH)" ]; then \
		echo "$(YELLOW)[WARNING] CUTLASS_PATH not set. Set it to your CUTLASS installation:$(NC)"; \
		echo "  export CUTLASS_PATH=/path/to/cutlass"; \
		echo "  or: make build CUTLASS_PATH=/path/to/cutlass"; \
		exit 1; \
	fi
	$(PYTHON) setup.py build_ext --inplace
	@echo "$(GREEN)[BUILD] Done!$(NC)"

clean: ## Clean build artifacts
	@echo "$(YELLOW)[CLEAN] Removing build artifacts...$(NC)"
	rm -rf build/ dist/ *.egg-info/ cute_flash_attn/*.so
	find . -name "*.so" -delete
	find . -name "*.o" -delete
	@echo "$(GREEN)[CLEAN] Done!$(NC)"

##@ Benchmark
prefill: ## Run Prefill benchmark only (128K context)
	@echo "$(BLUE)[BENCH] Running Prefill benchmark (128K)...$(NC)"
	$(PYTHON) -m benchmarks.bench_prefill --seq-len 131072 --iters 10

decode: ## Run Decode benchmark only (1→128K)
	@echo "$(BLUE)[BENCH] Running Decode benchmark (128K KV)...$(NC)"
	$(PYTHON) -m benchmarks.bench_decode --seq-len 131072 --iters 50

accuracy: ## Run accuracy validation
	@echo "$(BLUE)[TEST] Running accuracy tests...$(NC)"
	$(PYTHON) -m benchmarks.accuracy_test

report: ## Generate full speedup report (runs all benchmarks)
	@echo "$(BLUE)[REPORT] Generating full speedup report...$(NC)"
	$(PYTHON) -m benchmarks.generate_report

benchmark: prefill decode accuracy report ## Run all benchmarks + report

##@ Profiling
profile-prefill: ## Nsight Compute profiling for Prefill kernel
	@echo "$(BLUE)[PROFILE] Profiling Prefill kernel...$(NC)"
	bash scripts/profile_prefill.sh

profile-decode: ## Nsight Compute profiling for Decode kernel
	@echo "$(BLUE)[PROFILE] Profiling Decode kernel...$(NC)"
	bash scripts/profile_decode.sh

profile: profile-prefill profile-decode ## Run all profiling

##@ Help
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "$(GREEN)%-20s$(NC) %s\n", $$1, $$2}'

#!/bin/bash
# ============================================================================
# Nsight Compute Profiling — Prefill Kernel
# ============================================================================
# 用法:
#   bash scripts/profile_prefill.sh
#
# 前置条件:
#   - ncu 在 PATH 中 (Nsight Compute CLI)
#   - cutlass 环境变量 CUTLASS_PATH 已设置
#   - cute_flash_attn 已编译
#
# 分析目标:
#   - 确认 prefill kernel 是否为计算瓶颈 (compute-bound)
#   - SM 占用率 (achieved_occupancy)
#   - Tensor Core 利用率 (sm__inst_executed_pipe_tensor)
#   - 全局内存带宽 (dram__bytes_read, dram__bytes_write)
#   - L1/SMEM 命中率
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

OUTPUT_DIR="${PROJECT_DIR}/profiling_results"
mkdir -p "$OUTPUT_DIR"

echo "=============================================="
echo "Nsight Compute Profiling — Prefill Kernel"
echo "=============================================="
echo "Output dir: $OUTPUT_DIR"
echo ""

# Profile the prefill kernel specifically
# Use --kernel-name to filter only our kernel
# Use --launch-count to profile first few launches

NCU_CMD="ncu \
    --set full \
    --kernel-name flash_attn_prefill_kernel \
    --launch-count 1 \
    --launch-skip 0 \
    --csv \
    --log-file ${OUTPUT_DIR}/prefill_profile.csv \
    python -c \"
import torch
import sys, os
sys.path.insert(0, '${PROJECT_DIR}')
from benchmarks.baseline import AttentionConfig
from benchmarks.bench_prefill import prefill_sweep

config = AttentionConfig(
    batch_size=1,
    num_heads=32,
    seq_q=131072,
    seq_kv=131072,
    head_dim=128,
)
print('[PROFILE] Running prefill...')
results = prefill_sweep(config, iters=3)
print('[PROFILE] Done.')
\""

echo "Executing: ncu ... (this may take a while)"
echo ""
echo "Key metrics to watch:"
echo "  - sm__throughput.avg.pct_of_peak_sustained_elapsed"
echo "  - sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active"
echo "  - l1tex__throughput.avg.pct_of_peak_sustained_elapsed"
echo "  - dram__throughput.avg.pct_of_peak_sustained_elapsed"
echo "  - achieved_occupancy"
echo ""

eval $NCU_CMD

echo ""
echo "Profile saved to: ${OUTPUT_DIR}/prefill_profile.csv"
echo ""

# Quick summary extraction
if [ -f "${OUTPUT_DIR}/prefill_profile.csv" ]; then
    echo "--- Quick Summary ---"
    grep -i "occupancy\|tensor\|dram\|sm__throughput\|l1tex" "${OUTPUT_DIR}/prefill_profile.csv" | head -20
fi

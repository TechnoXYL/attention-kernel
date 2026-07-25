#!/bin/bash
# ============================================================================
# Nsight Compute Profiling — Decode Kernel
# ============================================================================
# 用法:
#   bash scripts/profile_decode.sh
#
# 分析目标:
#   - 确认 decode kernel 是否为访存瓶颈 (memory-bound)
#   - HBM 带宽利用率 (dram__throughput)
#   - SMEM 命中率 (l1tex__throughput)
#   - 寄存器压力 (register spill)
#   - 长延迟 stall 原因 (smsp__warp_cycles_per_issu_stall)
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

OUTPUT_DIR="${PROJECT_DIR}/profiling_results"
mkdir -p "$OUTPUT_DIR"

echo "=============================================="
echo "Nsight Compute Profiling — Decode Kernel"
echo "=============================================="
echo "Output dir: $OUTPUT_DIR"
echo ""

# Profile the decode kernel
# Decode is memory-bound, so we care about dram metrics

NCU_CMD="ncu \
    --set full \
    --kernel-name flash_attn_decode \
    --launch-count 1 \
    --launch-skip 0 \
    --csv \
    --log-file ${OUTPUT_DIR}/decode_profile.csv \
    python -c \"
import torch
import sys, os
sys.path.insert(0, '${PROJECT_DIR}')
from benchmarks.baseline import AttentionConfig
from benchmarks.bench_decode import decode_sweep

config = AttentionConfig(
    batch_size=1,
    num_heads=32,
    seq_kv=131072,
    head_dim=128,
)
print('[PROFILE] Running decode...')
results = decode_sweep(config, iters=3)
print('[PROFILE] Done.')
\""

echo "Executing: ncu ... (this may take a while)"
echo ""
echo "Key decode metrics to watch:"
echo "  - dram__bytes_read.sum / dram__bytes_write.sum"
echo "  - dram__throughput.avg.pct_of_peak_sustained_elapsed"
echo "  - l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit"
echo "  - smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active"
echo "  - smsp__average_warps_issue_stalled_wait_per_issue_active"
echo "  - register_spills (l1tex__t_sectors_pipe_lsu_mem_local_op_st)"
echo ""

eval $NCU_CMD

echo ""
echo "Profile saved to: ${OUTPUT_DIR}/decode_profile.csv"
echo ""

if [ -f "${OUTPUT_DIR}/decode_profile.csv" ]; then
    echo "--- Quick Summary ---"
    grep -i "dram\|l1tex\|mem.*global\|stall\|occupancy" "${OUTPUT_DIR}/decode_profile.csv" | head -20
fi

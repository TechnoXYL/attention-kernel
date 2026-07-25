#!/usr/bin/env python3
"""
bench_prefill.py — 128K 上下文 Prefill 阶段专项评测

测试目标:
    对比 CuTe Flash Attention (自研) 与官方 FlashAttention 在 128K
    上下文 Prefill 场景下的加速比。

运行方式:
    python -m benchmarks.bench_prefill          # 默认配置
    python -m benchmarks.bench_prefill --profile  # 额外 Nsight 分析
"""

import torch
import sys
import os
import time
import statistics
import json
from contextlib import contextmanager
from typing import Optional

# 确保项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from benchmarks.baseline import (
    AttentionConfig, BenchmarkResult, compute_flops,
    pytorch_sdpa_attention, official_flash_attention,
    HAS_FLASH_ATTN
)


def prefill_sweep(config: AttentionConfig, iters: int = 10) -> dict:
    """
    在 Prefill 场景下做完整 sweep, 返回结构化结果.
    """
    print("\n" + "▓" * 70)
    print("▓  PRE-FILL BENCHMARK — 128K Context")
    print("▓" * 70)
    print(f"  Config: batch={config.batch_size}, heads={config.num_heads}, "
          f"seq_q={config.seq_q}, seq_kv={config.seq_kv}, head_dim={config.head_dim}")

    device = torch.device("cuda")
    B, H, Sq, Sk, D = config.batch_size, config.num_heads, config.seq_q, config.seq_kv, config.head_dim
    flops = compute_flops(config)

    # 生成数据
    torch.manual_seed(3407)
    Q = torch.randn(B, H, Sq, D, device=device, dtype=config.dtype)
    K = torch.randn(B, H, Sk, D, device=device, dtype=config.dtype)
    V = torch.randn(B, H, Sk, D, device=device, dtype=config.dtype)

    print(f"\n{'─' * 60}")
    print(f"  GPU: {torch.cuda.get_device_name()}")
    print(f"  Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    print(f"  Theoretical Peak FLOPs: {flops / 1e12:.2f} TFLOPs")
    print(f"  Q memory: {Q.element_size() * Q.numel() / 1e9:.3f} GB")
    print(f"  KV memory: {K.element_size() * (K.numel() + V.numel()) / 1e9:.3f} GB")
    print(f"  Total input: {(Q.numel() + K.numel() + V.numel()) * Q.element_size() / 1e9:.3f} GB")
    print(f"{'─' * 60}")

    results = {}

    # ---- 1. PyTorch sdpa (baseline) ----
    name = "PyTorch sdpa (flash backend)"
    print(f"\n[{name}]")
    # 预热
    _ = pytorch_sdpa_attention(Q, K, V)
    torch.cuda.synchronize()

    times = []
    for i in range(iters):
        start = time.perf_counter()
        _ = pytorch_sdpa_attention(Q, K, V)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)

    t = statistics.median(times)
    bw = (Q.numel() + K.numel() + V.numel()) * 2 / t * 1e-6  # GB/s
    print(f"  Median time: {t:.2f} ms")
    print(f"  Throughput:  {flops / t / 1e9:.2f} TFLOPs")
    print(f"  Bandwidth:   {bw:.0f} GB/s")
    results["pytorch_sdpa"] = {
        "name": name, "time_ms": round(t, 3),
        "tflops": round(flops / t / 1e9, 3),
        "bandwidth_gbps": round(bw, 1)
    }

    # ---- 2. Official FlashAttention ----
    if HAS_FLASH_ATTN:
        name = "FlashAttention (official)"
        print(f"\n[{name}]")
        _ = official_flash_attention(Q, K, V)
        torch.cuda.synchronize()

        times = []
        for i in range(iters):
            start = time.perf_counter()
            _ = official_flash_attention(Q, K, V)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)

        t = statistics.median(times)
        bw = (Q.numel() + K.numel() + V.numel()) * 2 / t * 1e-6
        print(f"  Median time: {t:.2f} ms")
        print(f"  Throughput:  {flops / t / 1e9:.2f} TFLOPs")
        print(f"  Bandwidth:   {bw:.0f} GB/s")
        results["official_flash_attn"] = {
            "name": name, "time_ms": round(t, 3),
            "tflops": round(flops / t / 1e9, 3),
            "bandwidth_gbps": round(bw, 1)
        }
    else:
        results["official_flash_attn"] = {
            "name": "FlashAttention (official)", "time_ms": None,
            "note": "NOT INSTALLED — using PyTorch sdpa as proxy"
        }

    # ---- 3. CuTe Flash Attention (ours) ----
    name = "CuTe Flash Attn (OURS)"
    print(f"\n[{name}]")
    try:
        import cute_flash_attn
        _ = cute_flash_attn.flash_attn_prefill(Q, K, V)
        torch.cuda.synchronize()

        times = []
        for i in range(iters):
            start = time.perf_counter()
            _ = cute_flash_attn.flash_attn_prefill(Q, K, V)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)

        t_cute = statistics.median(times)
        bw = (Q.numel() + K.numel() + V.numel()) * 2 / t_cute * 1e-6
        print(f"  Median time: {t_cute:.2f} ms")
        print(f"  Throughput:  {flops / t_cute / 1e9:.2f} TFLOPs")
        print(f"  Bandwidth:   {bw:.0f} GB/s")

        results["cute_flash_attn"] = {
            "name": name, "time_ms": round(t_cute, 3),
            "tflops": round(flops / t_cute / 1e9, 3),
            "bandwidth_gbps": round(bw, 1)
        }
    except ImportError:
        print("  [SKIP] CuTe kernel not compiled.")
        results["cute_flash_attn"] = {
            "name": name, "time_ms": None,
            "note": "NOT COMPILED — run: pip install -e . or cmake build"
        }

    # ---- Speedup Summary ----
    print(f"\n{'─' * 60}")
    print("  SPEEDUP SUMMARY (vs PyTorch sdpa)")
    print(f"{'─' * 60}")

    baseline_t = results.get("pytorch_sdpa", {}).get("time_ms")
    if baseline_t:
        for key in results:
            t = results[key].get("time_ms")
            if t and key != "pytorch_sdpa":
                speedup = baseline_t / t
                results[key]["speedup_vs_sdpa"] = round(speedup, 2)
                print(f"  {results[key]['name']:40s} {speedup:.2f}x")

    # vs official FlashAttention
    if HAS_FLASH_ATTN and results.get("official_flash_attn", {}).get("time_ms"):
        fa_t = results["official_flash_attn"]["time_ms"]
        print(f"\n{'─' * 60}")
        print("  SPEEDUP SUMMARY (vs Official FlashAttention)")
        print(f"{'─' * 60}")
        for key in results:
            t = results[key].get("time_ms")
            if t and key != "official_flash_attn":
                speedup = fa_t / t
                results[key]["speedup_vs_flashattn"] = round(speedup, 2)
                print(f"  {results[key]['name']:40s} {speedup:.2f}x")

    print("▓" * 70)
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=131072,
                        help="Sequence length (default: 131072 = 128K)")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--profile", action="store_true",
                        help="Additionally run Nsight Compute profiling")
    parser.add_argument("--output", type=str, default="prefill_results.json",
                        help="Output JSON file for results")
    args = parser.parse_args()

    config = AttentionConfig(
        batch_size=args.batch_size,
        num_heads=args.num_heads,
        seq_q=args.seq_len,
        seq_kv=args.seq_len,
        head_dim=args.head_dim,
    )

    results = prefill_sweep(config, iters=args.iters)

    # 保存结果
    output_path = os.path.join(os.path.dirname(__file__), args.output)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")

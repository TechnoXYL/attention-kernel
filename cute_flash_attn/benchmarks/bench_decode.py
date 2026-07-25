#!/usr/bin/env python3
"""
bench_decode.py — 128K 上下文 Decode 阶段专项评测

Decode bottleneck:
    seq_q=1, seq_kv=128K → 访存密集型。每次 decode 只需读 1 个 query token，
    但必须扫描全部 128K KV cache。加速比主要由 HBM 带宽利用率决定。

运行方式:
    python -m benchmarks.bench_decode --seq-len 131072
"""

import torch
import sys
import os
import time
import statistics
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from benchmarks.baseline import (
    AttentionConfig, compute_flops, compute_bytes,
    pytorch_sdpa_attention, official_flash_attention,
    HAS_FLASH_ATTN
)


def decode_sweep(config: AttentionConfig, iters: int = 50) -> dict:
    """
    Decode 阶段完整评测，自动检测 bottleneck 类型。
    """
    # 确保是 decode 配置
    config.seq_q = 1

    print("\n" + "▓" * 70)
    print("▓  DECODE BENCHMARK — 128K KV Cache, Single Query")
    print("▓" * 70)
    print(f"  Config: batch={config.batch_size}, heads={config.num_heads}, "
          f"seq_q={config.seq_q}, seq_kv={config.seq_kv}, head_dim={config.head_dim}")

    device = torch.device("cuda")
    B, H, Sq, Sk, D = config.batch_size, config.num_heads, config.seq_q, config.seq_kv, config.head_dim
    flops = compute_flops(config)
    bytes_io = compute_bytes(config)

    # 算术强度分析
    ai = flops / bytes_io  # FLOPs per byte
    peak_ai = {
        "A100": 312e12 / (2039e9),   # ~153 FLOP/Byte
        "H100": 1979e12 / (3350e9),  # ~591 FLOP/Byte
        "V100": 125e12 / (900e9),    # ~139 FLOP/Byte
    }
    gpu_name = torch.cuda.get_device_name()
    gpu_peak_ai = next((v for k, v in peak_ai.items() if k in gpu_name), 150)

    bottleneck = "Memory-bound (访存瓶颈)" if ai < gpu_peak_ai else "Compute-bound (计算瓶颈)"
    print(f"  Arithmetic Intensity: {ai:.1f} FLOP/Byte")
    print(f"  GPU roof ({gpu_name[:15]}...): ~{gpu_peak_ai:.0f} FLOP/Byte")
    print(f"  Bottleneck: {bottleneck}")
    print(f"  Max achievable bandwidth util: {ai / gpu_peak_ai * 100:.1f}%")

    # 生成数据
    torch.manual_seed(3407)
    Q = torch.randn(B, H, Sq, D, device=device, dtype=config.dtype)
    K = torch.randn(B, H, Sk, D, device=device, dtype=config.dtype)
    V = torch.randn(B, H, Sk, D, device=device, dtype=config.dtype)

    print(f"\n{'─' * 60}")
    print(f"  GPU: {gpu_name}")
    print(f"  KV Cache Size: {K.element_size() * (K.numel() + V.numel()) / 1e9:.3f} GB")
    print(f"  Q size: {Q.element_size() * Q.numel() / 1024:.1f} KB (tiny)")
    print(f"{'─' * 60}")

    results = {}

    # ---- 1. PyTorch sdpa ----
    name = "PyTorch sdpa (flash backend)"
    print(f"\n[{name}]")
    _ = pytorch_sdpa_attention(Q, K, V)
    torch.cuda.synchronize()

    times = []
    for i in range(iters):
        start = time.perf_counter()
        _ = pytorch_sdpa_attention(Q, K, V)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)

    t = statistics.median(times)
    print(f"  Median time: {t:.2f} ms ({t*1000:.0f} us)")
    print(f"  Bandwidth:   {bytes_io / t / 1e6:.0f} GB/s")
    print(f"  Per-token:   {t:.3f} ms/token")
    results["pytorch_sdpa"] = {
        "name": name, "time_ms": round(t, 3),
        "bandwidth_gbps": round(bytes_io / t / 1e6, 1),
        "us_per_token": round(t * 1000, 1)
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
        print(f"  Median time: {t:.2f} ms ({t*1000:.0f} us)")
        print(f"  Bandwidth:   {bytes_io / t / 1e6:.0f} GB/s")
        print(f"  Per-token:   {t:.3f} ms/token")
        results["official_flash_attn"] = {
            "name": name, "time_ms": round(t, 3),
            "bandwidth_gbps": round(bytes_io / t / 1e6, 1),
            "us_per_token": round(t * 1000, 1)
        }
    else:
        results["official_flash_attn"] = {
            "name": "FlashAttention (official)", "time_ms": None,
            "note": "NOT INSTALLED"
        }

    # ---- 3. CuTe Flash Attention ----
    name = "CuTe Flash Attn (OURS)"
    print(f"\n[{name}]")
    try:
        import cute_flash_attn
        _ = cute_flash_attn.flash_attn_decode(Q, K, V)
        torch.cuda.synchronize()

        times = []
        for i in range(iters):
            start = time.perf_counter()
            _ = cute_flash_attn.flash_attn_decode(Q, K, V)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)

        t_cute = statistics.median(times)
        print(f"  Median time: {t_cute:.2f} ms ({t_cute*1000:.0f} us)")
        print(f"  Bandwidth:   {bytes_io / t_cute / 1e6:.0f} GB/s")
        print(f"  Per-token:   {t_cute:.3f} ms/token")
        results["cute_flash_attn"] = {
            "name": name, "time_ms": round(t_cute, 3),
            "bandwidth_gbps": round(bytes_io / t_cute / 1e6, 1),
            "us_per_token": round(t_cute * 1000, 1)
        }
    except ImportError:
        print("  [SKIP] CuTe kernel not compiled.")
        results["cute_flash_attn"] = {
            "name": name, "time_ms": None, "note": "NOT COMPILED"
        }

    # ---- Multi-query batch scaling ----
    print(f"\n{'─' * 60}")
    print("  BATCH SCALING (multiple queries sharing same KV cache)")
    print(f"{'─' * 60}")
    scaling = {}
    for bs in [1, 2, 4, 8, 16]:
        Qb = torch.randn(bs, H, 1, D, device=device, dtype=config.dtype)
        Kb = K.expand(bs, -1, -1, -1)
        Vb = V.expand(bs, -1, -1, -1)

        _ = pytorch_sdpa_attention(Qb, Kb, Vb)
        torch.cuda.synchronize()

        times = []
        for i in range(min(iters, 20)):
            start = time.perf_counter()
            _ = pytorch_sdpa_attention(Qb, Kb, Vb)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)

        t = statistics.median(times)
        scaling[bs] = {"time_ms": round(t, 3), "per_token_us": round(t * 1000 / bs, 1)}
        print(f"  batch={bs:2d}: {t:8.2f} ms ({t/bs:.3f} ms/token)")

    results["batch_scaling"] = scaling

    # ---- Speedup Summary ----
    print(f"\n{'─' * 60}")
    print("  DECODE SPEEDUP SUMMARY")
    print(f"{'─' * 60}")

    baseline_t = results.get("pytorch_sdpa", {}).get("time_ms")
    if baseline_t:
        for key in results:
            if isinstance(results[key], dict):
                t = results[key].get("time_ms")
                if t and key != "pytorch_sdpa":
                    speedup = baseline_t / t
                    results[key]["speedup_vs_sdpa"] = round(speedup, 2)
                    print(f"  {results[key]['name']:40s} {speedup:.2f}x")

    if HAS_FLASH_ATTN and results.get("official_flash_attn", {}).get("time_ms"):
        fa_t = results["official_flash_attn"]["time_ms"]
        print(f"\n  vs Official FlashAttention:")
        for key in results:
            if isinstance(results[key], dict):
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
    parser.add_argument("--seq-len", type=int, default=131072)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--output", type=str, default="decode_results.json")
    args = parser.parse_args()

    config = AttentionConfig(
        batch_size=args.batch_size,
        num_heads=args.num_heads,
        seq_kv=args.seq_len,
        head_dim=args.head_dim,
    )

    results = decode_sweep(config, iters=args.iters)

    output_path = os.path.join(os.path.dirname(__file__), args.output)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")

"""
baseline.py — PyTorch 标准 Multi-Head Attention 基线 & FlashAttention 对照

提供三个对照实现：
  1. pytorch_mha     — 标准 PyTorch scaled_dot_product_attention (使用 flash 后端)
  2. torch_ref_attn  — 纯 PyTorch 参考实现 (用于精度验证)
  3. flash_attn_v2   — 官方 flash-attn 库 (如果已安装, 作为性能分母)

使用方式:
    from benchmarks.baseline import benchmark_prefill, benchmark_decode
"""

import torch
import torch.nn.functional as F
import time
import statistics
from typing import Optional, Tuple, Callable
from dataclasses import dataclass

# ============================================================================
# 数据结构
# ============================================================================

@dataclass
class AttentionConfig:
    """128K 上下文下的 Attention 配置"""
    batch_size: int = 1
    num_heads: int = 32
    seq_q: int = 131072      # 128K prefill
    seq_kv: int = 131072     # 128K KV cache
    head_dim: int = 128
    dtype: torch.dtype = torch.float16

    def __post_init__(self):
        self.softmax_scale = 1.0 / (self.head_dim ** 0.5)

    def to_decode_config(self, batch_size: int = 1) -> "AttentionConfig":
        """转换为 decode 配置 (seq_q=1)"""
        return AttentionConfig(
            batch_size=batch_size,
            num_heads=self.num_heads,
            seq_q=1,
            seq_kv=self.seq_kv,
            head_dim=self.head_dim,
            dtype=self.dtype,
        )


@dataclass
class BenchmarkResult:
    name: str
    time_ms: float
    tflops: float
    bandwidth_gbps: float
    is_ref: bool = False  # True if this is the reference baseline

    def speedup_vs(self, other: "BenchmarkResult") -> float:
        """计算相对加速比"""
        return other.time_ms / self.time_ms if self.time_ms > 0 else float('inf')


# ============================================================================
# 实现 1: 标准 PyTorch MHA (使用 sdpa, 会自动选用 flash 后端)
# ============================================================================

def pytorch_sdpa_attention(
    Q: torch.Tensor,   # [B, H, Sq, D]
    K: torch.Tensor,   # [B, H, Sk, D]
    V: torch.Tensor,   # [B, H, Sk, D]
    is_causal: bool = False,
) -> torch.Tensor:
    """
    PyTorch scaled_dot_product_attention.
    PyTorch >= 2.0 会自动选用 FlashAttention 后端 (如果可用).
    这是我们加速比评测的 "分母" — 对标官方 flash attention.
    """
    # sdpa 期望 [B, H, S, D] 格式
    return F.scaled_dot_product_attention(
        Q, K, V,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=is_causal,
        scale=1.0 / (Q.size(-1) ** 0.5),
    )


# ============================================================================
# 实现 2: 纯 PyTorch 参考实现 — 用于精度验证 (不做任何优化)
# ============================================================================

def torch_reference_attention(
    Q: torch.Tensor,   # [B, H, Sq, D]
    K: torch.Tensor,   # [B, H, Sk, D]
    V: torch.Tensor,   # [B, H, Sk, D]
    is_causal: bool = False,
) -> torch.Tensor:
    """
    纯 PyTorch 参考实现 — 精度对齐的黄金标准。
    不使用任何融合优化, QK^T 完整展开在 HBM 上。
    注意: 128K 序列下会 OOM, 仅用于小序列精度验证。
    """
    scale = 1.0 / (Q.size(-1) ** 0.5)
    attn_weights = torch.matmul(Q, K.transpose(-2, -1)) * scale  # [B, H, Sq, Sk]

    if is_causal:
        mask = torch.triu(torch.ones(Q.size(-2), K.size(-2),
                                     device=Q.device, dtype=torch.bool), diagonal=1)
        attn_weights = attn_weights.masked_fill(mask, float('-inf'))

    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32)
    attn_weights = attn_weights.to(Q.dtype)
    output = torch.matmul(attn_weights, V)
    return output


# ============================================================================
# 实现 3: 官方 flash-attn 库 (如果已安装)
# ============================================================================

try:
    from flash_attn import flash_attn_func
    HAS_FLASH_ATTN = True
except ImportError:
    HAS_FLASH_ATTN = False
    def flash_attn_func(*args, **kwargs):
        raise NotImplementedError("flash-attn not installed")


def official_flash_attention(
    Q: torch.Tensor,   # [B, Sq, H, D]  — flash-attn 使用不同格式!
    K: torch.Tensor,   # [B, Sk, H, D]
    V: torch.Tensor,   # [B, Sk, H, D]
    is_causal: bool = False,
) -> torch.Tensor:
    """
    官方 FlashAttention 实现 (flash-attn 库).
    注意: flash-attn 要求 [B, S, H, D] 格式 (不同于 PyTorch 的 [B, H, S, D]).
    """
    if not HAS_FLASH_ATTN:
        return pytorch_sdpa_attention(
            Q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2), is_causal
        ).transpose(1, 2)

    # flash-attn 使用 [B, S, H, D] 格式
    # 我们的 QKV 是 [B, H, S, D], 需要 transpose
    B, H, Sq, D = Q.shape
    Q_fa = Q.transpose(1, 2).contiguous()  # [B, S, H, D]
    K_fa = K.transpose(1, 2).contiguous()
    V_fa = V.transpose(1, 2).contiguous()

    O_fa = flash_attn_func(
        Q_fa, K_fa, V_fa,
        dropout_p=0.0,
        softmax_scale=1.0 / (D ** 0.5),
        causal=is_causal,
    )  # [B, S, H, D]

    return O_fa.transpose(1, 2).contiguous()  # 转回 [B, H, S, D]


# ============================================================================
# FLOPs / Bandwidth 计算
# ============================================================================

def compute_flops(config: AttentionConfig) -> float:
    """计算 Attention 的理论 FLOPs (不包含 softmax)"""
    B, H, Sq, Sk, D = config.batch_size, config.num_heads, config.seq_q, config.seq_kv, config.head_dim
    # QK^T: 2 * B * H * Sq * Sk * D
    # PV:   2 * B * H * Sq * Sk * D
    return 4.0 * B * H * Sq * Sk * D


def compute_bytes(config: AttentionConfig) -> float:
    """计算 Attention 的理论 HBM 读写字节数"""
    B, H, Sq, Sk, D = config.batch_size, config.num_heads, config.seq_q, config.seq_kv, config.head_dim
    elem_size = 2  # fp16 = 2 bytes
    # Q: B*H*Sq*D read
    # K: B*H*Sk*D read
    # V: B*H*Sk*D read
    # O: B*H*Sq*D write
    # 标准 MHA 还需读/写中间 S 矩阵: B*H*Sq*Sk
    bytes_standard = elem_size * B * H * (
        Sq * D +  # Q read
        Sk * D +  # K read
        Sk * D +  # V read
        Sq * D +  # O write
        Sq * Sk * 2  # S read + write (fp32)
    )
    # FlashAttention 消除了 S 的 HBM 读写
    bytes_flash = elem_size * B * H * (
        Sq * D + Sk * D + Sk * D + Sq * D  # QKV read, O write only
    )
    return bytes_flash  # 返回 FlashAttention 级别的 I/O


# ============================================================================
# Benchmark 框架
# ============================================================================

def warmup(fn: Callable, *args, iters: int = 5, **kwargs):
    """预热 GPU kernel"""
    for _ in range(iters):
        fn(*args, **kwargs)
    torch.cuda.synchronize()


def benchmark_kernel(
    fn: Callable,
    *args,
    name: str = "kernel",
    iters: int = 20,
    warmup_iters: int = 5,
    **kwargs,
) -> BenchmarkResult:
    """对 kernel 进行精确计时并返回 BenchmarkResult"""
    # 预热
    warmup(fn, *args, iters=warmup_iters, **kwargs)

    # 正式计时
    times = []
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    for _ in range(iters):
        start_event.record()
        fn(*args, **kwargs)
        end_event.record()
        torch.cuda.synchronize()
        times.append(start_event.elapsed_time(end_event))

    avg_time = statistics.median(times)  # 使用中位数避免异常值

    # 计算吞吐指标
    # 这里需要知道 config 来计算 FLOPs, 由调用者传入
    return BenchmarkResult(
        name=name,
        time_ms=avg_time,
        tflops=0.0,   # 由调用者填入
        bandwidth_gbps=0.0,
    )


# ============================================================================
# Prefill / Decode Benchmark 入口
# ============================================================================

def benchmark_prefill(
    config: Optional[AttentionConfig] = None,
    iters: int = 10,
) -> dict:
    """
    在 128K prefill 场景下评测全部实现.
    返回包含各 kernel 耗时和加速比的字典.
    """
    if config is None:
        config = AttentionConfig()

    print("=" * 70)
    print(f"PRE-FILL BENCHMARK: seq_q={config.seq_q}, seq_kv={config.seq_kv}")
    print(f"  batch={config.batch_size}, heads={config.num_heads}, "
          f"head_dim={config.head_dim}, dtype={config.dtype}")
    flops = compute_flops(config)
    bytes_io = compute_bytes(config)
    print(f"  Theoretical FLOPs: {flops / 1e12:.2f} TFLOPs")
    print(f"  Theoretical I/O:   {bytes_io / 1e9:.2f} GB")
    print("=" * 70)

    device = torch.device("cuda")
    B, H, Sq, Sk, D = config.batch_size, config.num_heads, config.seq_q, config.seq_kv, config.head_dim

    # 生成测试数据
    torch.manual_seed(42)
    Q = torch.randn(B, H, Sq, D, device=device, dtype=config.dtype)
    K = torch.randn(B, H, Sk, D, device=device, dtype=config.dtype)
    V = torch.randn(B, H, Sk, D, device=device, dtype=config.dtype)

    results = {}

    # --- 1. PyTorch sdpa (baseline / denominator) ---
    print("[1/3] Benchmarking PyTorch sdpa (Flash backend)...")
    O_sdpa = pytorch_sdpa_attention(Q, K, V)
    torch.cuda.synchronize()

    times_sdpa = []
    for i in range(iters):
        start = time.perf_counter()
        O_sdpa = pytorch_sdpa_attention(Q, K, V)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        times_sdpa.append(elapsed)
    t_sdpa = statistics.median(times_sdpa)
    results["pytorch_sdpa"] = BenchmarkResult(
        name="PyTorch sdpa (baseline)",
        time_ms=t_sdpa,
        tflops=flops / t_sdpa / 1e9,
        bandwidth_gbps=bytes_io / t_sdpa / 1e6,
        is_ref=True,
    )
    print(f"  => {t_sdpa:.2f} ms ({flops / t_sdpa / 1e9:.2f} TFLOPs)")

    # --- 2. 官方 flash-attn (如果已安装) ---
    if HAS_FLASH_ATTN:
        print("[2/3] Benchmarking official flash-attn...")
        O_fa = official_flash_attention(Q, K, V)
        torch.cuda.synchronize()

        times_fa = []
        for i in range(iters):
            start = time.perf_counter()
            O_fa = official_flash_attention(Q, K, V)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            times_fa.append(elapsed)
        t_fa = statistics.median(times_fa)
        results["official_flash_attn"] = BenchmarkResult(
            name="Official FlashAttention",
            time_ms=t_fa,
            tflops=flops / t_fa / 1e9,
            bandwidth_gbps=bytes_io / t_fa / 1e6,
            is_ref=True,
        )
        print(f"  => {t_fa:.2f} ms ({flops / t_fa / 1e9:.2f} TFLOPs)")
    else:
        print("[2/3] official flash-attn NOT installed, skipping...")

    # --- 3. CuTe Flash Attention (自研) ---
    print("[3/3] Benchmarking CuTe Flash Attention (ours)...")
    try:
        import cute_flash_attn
        O_cute = cute_flash_attn.flash_attn_prefill(Q, K, V)
        torch.cuda.synchronize()

        times_cute = []
        for i in range(iters):
            start = time.perf_counter()
            O_cute = cute_flash_attn.flash_attn_prefill(Q, K, V)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            times_cute.append(elapsed)
        t_cute = statistics.median(times_cute)
        results["cute_flash_attn"] = BenchmarkResult(
            name="CuTe Flash Attn (ours)",
            time_ms=t_cute,
            tflops=flops / t_cute / 1e9,
            bandwidth_gbps=bytes_io / t_cute / 1e9,
        )
        print(f"  => {t_cute:.2f} ms ({flops / t_cute / 1e9:.2f} TFLOPs)")

        # 计算加速比
        if "pytorch_sdpa" in results:
            speedup_vs_sdpa = results["pytorch_sdpa"].speedup_vs(results["cute_flash_attn"])
            print(f"  => Speedup vs PyTorch sdpa: {speedup_vs_sdpa:.2f}x")
        if "official_flash_attn" in results:
            speedup_vs_fa = results["official_flash_attn"].speedup_vs(results["cute_flash_attn"])
            print(f"  => Speedup vs FlashAttention: {speedup_vs_fa:.2f}x")
    except ImportError:
        print("  => CuTe kernel NOT compiled, skipping...")
        results["cute_flash_attn"] = None

    print("=" * 70)
    return results


def benchmark_decode(
    config: Optional[AttentionConfig] = None,
    iters: int = 30,
) -> dict:
    """
    在 128K decode 场景下评测全部实现.
    decode: seq_q=1, seq_kv=128K
    """
    if config is None:
        config = AttentionConfig()
    config = config.to_decode_config()

    print("=" * 70)
    print(f"DECODE BENCHMARK: seq_q={config.seq_q}, seq_kv={config.seq_kv}")
    print(f"  batch={config.batch_size}, heads={config.num_heads}, "
          f"head_dim={config.head_dim}, dtype={config.dtype}")
    flops = compute_flops(config)
    bytes_io = compute_bytes(config)
    print(f"  Theoretical FLOPs: {flops / 1e9:.2f} GFLOPs")
    print(f"  Theoretical I/O:   {bytes_io / 1e9:.2f} GB")
    arithmetic_intensity = flops / bytes_io
    print(f"  Arithmetic Intensity: {arithmetic_intensity:.2f} FLOP/Byte")
    print(f"  => {'Compute-bound' if arithmetic_intensity > 100 else 'Memory-bound'}")
    print("=" * 70)

    device = torch.device("cuda")
    B, H, Sq, Sk, D = config.batch_size, config.num_heads, config.seq_q, config.seq_kv, config.head_dim

    torch.manual_seed(42)
    Q = torch.randn(B, H, Sq, D, device=device, dtype=config.dtype)
    K = torch.randn(B, H, Sk, D, device=device, dtype=config.dtype)
    V = torch.randn(B, H, Sk, D, device=device, dtype=config.dtype)

    results = {}

    # --- 1. PyTorch sdpa ---
    print("[1/3] Benchmarking PyTorch sdpa (Flash backend)...")
    O = pytorch_sdpa_attention(Q, K, V)
    torch.cuda.synchronize()

    times = []
    for i in range(iters):
        start = time.perf_counter()
        O = pytorch_sdpa_attention(Q, K, V)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    t_sdpa = statistics.median(times)
    results["pytorch_sdpa"] = BenchmarkResult(
        name="PyTorch sdpa (baseline)",
        time_ms=t_sdpa,
        tflops=flops / t_sdpa / 1e9,
        bandwidth_gbps=bytes_io / t_sdpa / 1e6,
        is_ref=True,
    )
    print(f"  => {t_sdpa:.2f} ms ({bytes_io / t_sdpa / 1e6:.2f} GB/s)")

    # --- 2. 官方 flash-attn ---
    if HAS_FLASH_ATTN:
        print("[2/3] Benchmarking official flash-attn...")
        O = official_flash_attention(Q, K, V)
        torch.cuda.synchronize()

        times = []
        for i in range(iters):
            start = time.perf_counter()
            O = official_flash_attention(Q, K, V)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        t_fa = statistics.median(times)
        results["official_flash_attn"] = BenchmarkResult(
            name="Official FlashAttention",
            time_ms=t_fa,
            tflops=flops / t_fa / 1e9,
            bandwidth_gbps=bytes_io / t_fa / 1e6,
            is_ref=True,
        )
        print(f"  => {t_fa:.2f} ms ({bytes_io / t_fa / 1e6:.2f} GB/s)")
    else:
        print("[2/3] official flash-attn NOT installed, skipping...")

    # --- 3. CuTe Flash Attention ---
    print("[3/3] Benchmarking CuTe Flash Attention (ours)...")
    try:
        import cute_flash_attn
        O = cute_flash_attn.flash_attn_decode(Q, K, V)
        torch.cuda.synchronize()

        times = []
        for i in range(iters):
            start = time.perf_counter()
            O = cute_flash_attn.flash_attn_decode(Q, K, V)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        t_cute = statistics.median(times)
        results["cute_flash_attn"] = BenchmarkResult(
            name="CuTe Flash Attn (ours)",
            time_ms=t_cute,
            tflops=flops / t_cute / 1e9,
            bandwidth_gbps=bytes_io / t_cute / 1e6,
        )
        print(f"  => {t_cute:.2f} ms ({bytes_io / t_cute / 1e6:.2f} GB/s)")

        if "pytorch_sdpa" in results:
            sp = results["cute_flash_attn"].speedup_vs(results["pytorch_sdpa"])
            print(f"  => Speedup vs PyTorch sdpa: {sp:.2f}x")
        if "official_flash_attn" in results:
            sp = results["cute_flash_attn"].speedup_vs(results["official_flash_attn"])
            print(f"  => Speedup vs FlashAttention: {sp:.2f}x")
    except ImportError:
        print("  => CuTe kernel NOT compiled, skipping...")
        results["cute_flash_attn"] = None

    print("=" * 70)
    return results


# ============================================================================
# 精度验证
# ============================================================================

def accuracy_test(
    config: Optional[AttentionConfig] = None,
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> bool:
    """
    在小序列长度下验证 CuTe kernel 与 PyTorch 参考实现的精度对齐.
    大序列无法运行参考实现 (OOM), 所以用小序列测试正确性.
    """
    if config is None:
        config = AttentionConfig(seq_q=1024, seq_kv=1024)

    print("=" * 70)
    print("ACCURACY TEST: CuTe Flash Attn vs PyTorch Reference")
    print(f"  seq_q={config.seq_q}, seq_kv={config.seq_kv}, "
          f"heads={config.num_heads}, head_dim={config.head_dim}")
    print("=" * 70)

    device = torch.device("cuda")
    torch.manual_seed(12345)
    Q = torch.randn(config.batch_size, config.num_heads, config.seq_q,
                     config.head_dim, device=device, dtype=config.dtype)
    K = torch.randn(config.batch_size, config.num_heads, config.seq_kv,
                     config.head_dim, device=device, dtype=config.dtype)
    V = torch.randn(config.batch_size, config.num_heads, config.seq_kv,
                     config.head_dim, device=device, dtype=config.dtype)

    # 参考实现
    O_ref = torch_reference_attention(Q, K, V).float()

    # CuTe kernel
    try:
        import cute_flash_attn
        O_cute = cute_flash_attn.flash_attn_forward(Q, K, V).float()
    except ImportError:
        print("[SKIP] CuTe kernel not compiled.")
        return False

    max_diff = (O_ref - O_cute).abs().max().item()
    mean_diff = (O_ref - O_cute).abs().mean().item()
    cos_sim = F.cosine_similarity(
        O_ref.reshape(-1, config.head_dim),
        O_cute.reshape(-1, config.head_dim),
        dim=-1
    ).mean().item()

    print(f"  Max absolute diff:   {max_diff:.6e}")
    print(f"  Mean absolute diff:  {mean_diff:.6e}")
    print(f"  Mean cosine sim:     {cos_sim:.6f}")

    passed = (max_diff < atol) or (cos_sim > 0.999)
    if passed:
        print("  RESULT: PASSED ✓  (精度对齐)")
    else:
        print(f"  RESULT: FAILED ✗  (max_diff={max_diff:.2e} > atol={atol})")

    print("=" * 70)
    return passed


# ============================================================================
# 命令行入口
# ============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Flash Attention Baseline & Benchmark")
    parser.add_argument("--mode", choices=["prefill", "decode", "accuracy", "all"],
                        default="all", help="Benchmark mode")
    parser.add_argument("--iters", type=int, default=10,
                        help="Number of benchmark iterations")
    parser.add_argument("--head-dim", type=int, default=128,
                        help="Head dimension (64, 80, 128, 256)")
    parser.add_argument("--num-heads", type=int, default=32,
                        help="Number of attention heads")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Batch size")
    args = parser.parse_args()

    config = AttentionConfig(
        batch_size=args.batch_size,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
    )

    if args.mode in ("prefill", "all"):
        benchmark_prefill(config, iters=args.iters)
    if args.mode in ("decode", "all"):
        benchmark_decode(config, iters=args.iters)
    if args.mode in ("accuracy", "all"):
        accuracy_test()

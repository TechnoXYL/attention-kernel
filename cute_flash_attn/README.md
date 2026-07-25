# CuTe Flash Attention — 128K Context, Dual-Phase Optimized

基于 **NVIDIA CuTe DSL** (CUTLASS 3.x) 实现的高性能 Flash Attention 算子，针对 Agent 长输入场景固定 **128K 上下文**，分 **Prefill** 与 **Decode** 两个阶段分别优化。

## 架构概述

```
cute_flash_attn/
├── include/cute_flash_attn/
│   ├── kernel_traits.h        # 内核配置 (tile size, warp count, MMA atom)
│   ├── gemm_ops.cuh           # CuTe TiledMMA / TiledCopy 抽象层
│   ├── softmax.cuh            # Online Softmax (增量, 数值稳定)
│   ├── utils.cuh              # 工具函数 (FP16 向量化存取, 归约)
│   ├── flash_attn_prefill.cuh # Prefill-optimized kernel
│   └── flash_attn_decode.cuh  # Decode-optimized kernel
├── src/
│   └── flash_attn_binding.cu  # PyTorch C++ 扩展绑定
├── benchmarks/
│   ├── baseline.py            # PyTorch SDPA / FlashAttention 对照
│   ├── bench_prefill.py       # Prefill 专项评测
│   ├── bench_decode.py        # Decode 专项评测
│   ├── accuracy_test.py       # 精度对齐验证
│   └── generate_report.py     # 双阶段加速比报告生成
├── scripts/
│   ├── profile_prefill.sh     # Nsight Compute Prefill 分析
│   └── profile_decode.sh      # Nsight Compute Decode 分析
├── setup.py                   # PyTorch 扩展编译
└── CMakeLists.txt             # CMake 构建 (备选)
```

## 核心算法

### Flash Attention Tiling

```
For each Q block (Br rows):
  O_block = 0, l = 0, m = -inf

  For each KV block (Bc rows):
    Load Q_block, K_block, V_block → SRAM
    S = Q_block @ K_block^T / sqrt(d)     # [Br x Bc]
    (m, l, O_block) = online_softmax_update(S, V_block, m, l, O_block)

  O_block /= l                              # Final normalization
  Write O_block → HBM
```

### Online Softmax

避免存储完整 `S ∈ R^(N×N)` 矩阵，增量维护每行的 `max` 和 `sum(exp)`：

```
m_new = max(m_old, rowmax(S))
P = exp(S - m_new)
l_new = exp(m_old - m_new) * l_old + rowsum(P)
O = diag(exp(m_old - m_new)) * O + P @ V
```

## 双阶段优化策略

| 特性 | Prefill (128K→128K) | Decode (1→128K) |
|------|---------------------|-----------------|
| **瓶颈** | 计算密集型 | 访存密集型 |
| **Br (Q tile)** | 128 | 1-16 |
| **Bc (KV tile)** | 128 | 256 |
| **Warps** | 8 | 4 |
| **SMEM (KB)** | ~128 | ~64 |
| **关键优化** | Tensor Core 大 tile | KV streaming 单次遍历 |
| **预期加速比** | 1.1-1.3x vs FlashAttn | 1.05-1.15x vs FlashAttn |

## 快速开始

### 前置条件

- CUDA Toolkit ≥ 11.8
- PyTorch ≥ 2.0
- [CUTLASS 3.x](https://github.com/NVIDIA/cutlass) (提供 CuTe 头文件)
- (可选) [flash-attn](https://github.com/Dao-AILab/flash-attention) (对照基准)
- (可选) Nsight Compute (profiling)

### 编译

```bash
# 设置 CUTLASS 路径
git clone https://github.com/NVIDIA/cutlass.git
export CUTLASS_PATH=$(pwd)/cutlass

# 编译 PyTorch 扩展
cd cute_flash_attn
python setup.py install

# 或使用 CMake
mkdir build && cd build
cmake .. -DCUTLASS_PATH=$CUTLASS_PATH -DCMAKE_PREFIX_PATH=$(python -c "import torch; print(torch.utils.cmake_prefix_path)")
make -j
```

### 运行 Benchmark

```bash
# 完整评测 + 报告生成
python -m benchmarks.generate_report

# 仅 Prefill
python -m benchmarks.bench_prefill --seq-len 131072

# 仅 Decode
python -m benchmarks.bench_decode --seq-len 131072

# 精度验证
python -m benchmarks.accuracy_test
```

### Nsight Compute Profiling

```bash
# Prefill 瓶颈分析
bash scripts/profile_prefill.sh

# Decode 瓶颈分析
bash scripts/profile_decode.sh
```

## GPU 存储层级与 Attention 访存分析

| 存储层级 | 容量 | 带宽 | 用途 |
|----------|------|------|------|
| **寄存器** | 256 KB/SM | ~100 TB/s | MMA 中间结果 |
| **共享内存 (SRAM)** | ~164 KB/SM (A100) | ~19 TB/s | Q/K/V 分块存储 |
| **HBM** | 40/80 GB | ~2 TB/s (A100) | 完整 Q/K/V/O 张量 |

Attention 是访存密集算子的原因：
- **标准 MHA**: QK^T 产生 `O(N²)` 中间矩阵 → HBM 读写 ~4N² 字节
- **FlashAttention**: 分块后每个元素只从 HBM 读一次 → 读写 ~O(Nd)

## 引用

- [FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135) (Dao et al., 2022)
- [FlashAttention-2: Faster Attention with Better Parallelism](https://arxiv.org/abs/2307.08691) (Dao, 2023)
- [CUTLASS: CUDA Templates for Linear Algebra](https://github.com/NVIDIA/cutlass)
- [CuTe DSL Documentation](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cute/00_quickstart.md)

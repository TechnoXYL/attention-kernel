#pragma once

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/arch/arch.h>
#include <cutlass/arch/mma.h>   // Required for cutlass::arch::OpClassTensorOp

namespace cute_flash_attn {

// ============================================================================
// Kernel Configuration Traits
// ============================================================================
// Defines tile sizes, warp counts, and MMA instruction selection for
// different GPU architectures and attention phases (prefill vs decode).

enum class Phase { Prefill, Decode };

// Base configuration struct — specialized below
template <int HeadDim_, Phase phase_, typename ArchTag_>
struct KernelConfig {
    static constexpr int HeadDim = HeadDim_;
    static constexpr Phase phase = phase_;
    using ArchTag = ArchTag_;

    // Tile sizes
    static constexpr int Br = 0;  // Q tile rows
    static constexpr int Bc = 0;  // KV tile rows
    static constexpr int NumWarps = 0;
    static constexpr int NumThreads = 0;

    // MMA instruction atom
    using MMA_Op = void;
    static constexpr int MMA_M = 0;
    static constexpr int MMA_N = 0;
    static constexpr int MMA_K = 0;
};

// ============================================================================
// SM80 (A100) Configurations
// ============================================================================
using Sm80 = cutlass::arch::Sm80;

// --- Prefill: large tiles to maximize compute throughput ---
template <int HeadDim_>
struct KernelConfig<HeadDim_, Phase::Prefill, Sm80> {
    static constexpr int HeadDim = HeadDim_;
    static constexpr Phase phase = Phase::Prefill;
    using ArchTag = Sm80;

    // Prefill: process many queries at once with large tiles
    static constexpr int Br = 128;    // 128 queries per tile
    static constexpr int Bc = 128;    // 128 KV per tile
    static constexpr int NumWarps = 8; // 8 warps = 256 threads
    static constexpr int NumThreads = NumWarps * 32;

    // MMA: 16x8x16 FP16 Tensor Core
    using MMA_Op = cutlass::arch::OpClassTensorOp;
    static constexpr int MMA_M = 16;
    static constexpr int MMA_N = 8;
    static constexpr int MMA_K = 16;
};

// --- Decode: minimal query tiles, maximize KV streaming bandwidth ---
template <int HeadDim_>
struct KernelConfig<HeadDim_, Phase::Decode, Sm80> {
    static constexpr int HeadDim = HeadDim_;
    static constexpr Phase phase = Phase::Decode;
    using ArchTag = Sm80;

    // Decode: single query (or very few)
    static constexpr int Br = 16;     // Small Q tile (can be 1)
    static constexpr int Bc = 256;    // Large KV tile to stream through
    static constexpr int NumWarps = 4; // 4 warps, balance occupancy
    static constexpr int NumThreads = NumWarps * 32;

    using MMA_Op = cutlass::arch::OpClassTensorOp;
    static constexpr int MMA_M = 16;
    static constexpr int MMA_N = 8;
    static constexpr int MMA_K = 16;
};

// ============================================================================
// SM90 (H100) Configurations — uses larger MMA tiles and async copy
// ============================================================================
using Sm90 = cutlass::arch::Sm90;

template <int HeadDim_>
struct KernelConfig<HeadDim_, Phase::Prefill, Sm90> {
    static constexpr int HeadDim = HeadDim_;
    static constexpr Phase phase = Phase::Prefill;
    using ArchTag = Sm90;

    static constexpr int Br = 128;
    static constexpr int Bc = 128;
    static constexpr int NumWarps = 8;
    static constexpr int NumThreads = NumWarps * 32;

    using MMA_Op = cutlass::arch::OpClassTensorOp;
    static constexpr int MMA_M = 16;
    static constexpr int MMA_N = 16;
    static constexpr int MMA_K = 16;
};

template <int HeadDim_>
struct KernelConfig<HeadDim_, Phase::Decode, Sm90> {
    static constexpr int HeadDim = HeadDim_;
    static constexpr Phase phase = Phase::Decode;
    using ArchTag = Sm90;

    static constexpr int Br = 16;
    static constexpr int Bc = 256;
    static constexpr int NumWarps = 4;
    static constexpr int NumThreads = NumWarps * 32;

    using MMA_Op = cutlass::arch::OpClassTensorOp;
    static constexpr int MMA_M = 16;
    static constexpr int MMA_N = 16;
    static constexpr int MMA_K = 16;
};

// ============================================================================
// Computed constants from config
// ============================================================================
template <typename Config>
struct KernelTraits {
    static constexpr int Br = Config::Br;
    static constexpr int Bc = Config::Bc;
    static constexpr int HeadDim = Config::HeadDim;
    static constexpr int NumWarps = Config::NumWarps;
    static constexpr int NumThreads = NumWarps * 32;

    // MMA tile dimensions for S = Q @ K^T
    // Q: [Br, HeadDim]  K: [Bc, HeadDim]  -> S: [Br, Bc]
    static constexpr int MMA_M_QK = Config::MMA_M;
    static constexpr int MMA_N_QK = Config::MMA_N;
    static constexpr int MMA_K_QK = Config::MMA_K;

    // MMA tile dimensions for O += P @ V
    // P: [Br, Bc]  V: [Bc, HeadDim]  -> O: [Br, HeadDim]
    static constexpr int MMA_M_PV = Config::MMA_M;
    static constexpr int MMA_N_PV = Config::HeadDim / Config::MMA_K;
    static constexpr int MMA_K_PV = Config::MMA_N;

    // Tile counts
    static constexpr int QK_Tiles_M = (Br + MMA_M_QK - 1) / MMA_M_QK;
    static constexpr int QK_Tiles_N = (Bc + MMA_N_QK - 1) / MMA_N_QK;
    static constexpr int QK_Tiles_K = (HeadDim + MMA_K_QK - 1) / MMA_K_QK;

    static constexpr int PV_Tiles_M = (Br + MMA_M_PV - 1) / MMA_M_PV;
    static constexpr int PV_Tiles_N = (HeadDim + MMA_N_PV - 1) / MMA_N_PV;
    static constexpr int PV_Tiles_K = (Bc + MMA_K_PV - 1) / MMA_K_PV;

    // SRAM estimation (in bytes, fp16)
    static constexpr size_t SmemSizeQ = Br * HeadDim * 2;
    static constexpr size_t SmemSizeK = Bc * HeadDim * 2;
    static constexpr size_t SmemSizeV = Bc * HeadDim * 2;
    static constexpr size_t SmemSizeS = Br * Bc * 2;
    static constexpr size_t SmemSizeO = Br * HeadDim * 2;
    static constexpr size_t SmemSizeAux = Br * 4 * 2;  // m, l buffers (fp32)

    static constexpr size_t TotalSmemEstimate =
        SmemSizeQ + SmemSizeK + SmemSizeV + SmemSizeS + SmemSizeO + SmemSizeAux;
};

// ============================================================================
// Device query helper
// ============================================================================
inline int get_sm_count() {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceProp props;
    cudaGetDeviceProperties(&props, dev);
    return props.multiProcessorCount;
}

}  // namespace cute_flash_attn

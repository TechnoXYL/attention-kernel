#pragma once

#include <cute/tensor.hpp>
#include <cute/atom/mma_traits.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cutlass/numeric_types.h>

namespace cute_flash_attn {

// ============================================================================
// CuTe GEMM operation abstractions for Flash Attention
// ============================================================================
// This header encapsulates the MMA (Matrix Multiply-Accumulate) atom
// selection and tiled MMA construction using CuTe DSL.

using namespace cute;

// ---------------------------------------------------------------------------
// MMA Atoms for different precision combinations
// ---------------------------------------------------------------------------

// SM80: A100 — FP16 input, FP32 accumulate
using MMA_FP16_SM80 = SM80_16x8x16_F16F16F16F16_TN;

// SM80 alternative: larger tile for throughput
using MMA_FP16_SM80_LARGE = SM80_16x8x8_F32F16F16F32_TN;

// SM90: H100 — uses wgmma instructions
#ifdef CUTE_SM90_SUPPORTED
using MMA_FP16_SM90 = SM90_64x16x16_F16F16F16F16_TN;
#endif

// ---------------------------------------------------------------------------
// Construct a TiledMMA for Q @ K^T  (TN layout: Q row-major, K col-major)
// ---------------------------------------------------------------------------
template <int Br, int Bc, int HeadDim>
struct QK_TiledMMA {
    // Atom: 16x8x16 FP16 Tensor Core
    using MMA_Atom = MMA_FP16_SM80;

    // Warp arrangement: tile the MMA across warps
    // Layout<2,2,1> = 4 warps collaborating on one MMA tile
    using TiledMMA_Type = decltype(make_tiled_mma(
        MMA_Atom{},
        Layout<Shape<Int<2>, Int<2>, Int<1>>>{},  // 2x2 warp tile
        Tile<Int<Br / 16>, Int<Bc / 8>, Int<HeadDim / 16>>{}
    ));
};

// ---------------------------------------------------------------------------
// Construct a TiledMMA for P @ V  (NN layout: P row-major, V row-major)
// ---------------------------------------------------------------------------
template <int Br, int Bc, int HeadDim>
struct PV_TiledMMA {
    // For P@V, we need NN variant
    // SM80_16x8x16_F16F16F16F16_NN (if available) or manual transpose
    using MMA_Atom = MMA_FP16_SM80;  // Fallback: will handle in kernel

    using TiledMMA_Type = decltype(make_tiled_mma(
        MMA_Atom{},
        Layout<Shape<Int<2>, Int<2>, Int<1>>>{},
        Tile<Int<Br / 16>, Int<HeadDim / 8>, Int<Bc / 16>>{}
    ));
};

// ---------------------------------------------------------------------------
// Copy atoms for GMEM <-> SMEM data movement
// ---------------------------------------------------------------------------
template <int ElemsPerLoad>
struct LoadAtom {
    // SM80: Use 128-bit loads (8 x fp16) for maximum bandwidth
    using Copy_Atom = AutoVectorizingCopyAtom;
    using TiledCopy_Type = decltype(make_tiled_copy(
        Copy_Atom{},
        Layout<Shape<Int<ElemsPerLoad>>>{},
        Layout<Shape<Int<1>>>{}
    ));
};

// 128-bit load: 8 fp16 elements
using TiledCopy_FP16x8 = typename LoadAtom<8>::TiledCopy_Type;

// 64-bit load: 4 fp16 elements
using TiledCopy_FP16x4 = typename LoadAtom<4>::TiledCopy_Type;

// ---------------------------------------------------------------------------
// GEMM helper: perform a single MMA tile computation
// ---------------------------------------------------------------------------
template <typename TiledMMA, typename TA, typename TB, typename TC>
CUTE_HOST_DEVICE
void gemm_tile(
    const TiledMMA& mma,
    const TA& tA,
    const TB& tB,
    TC& tC)
{
    // ThrMMA provides per-thread access to MMA operations
    auto thr_mma = mma.get_slice(threadIdx.x % 32);

    // Partition inputs for this thread
    auto tCrA = thr_mma.partition_fragment_A(tA);
    auto tCrB = thr_mma.partition_fragment_B(tB);
    auto tCrC = thr_mma.partition_fragment_C(tC);

    // Execute MMA
    cute::gemm(mma, tCrA, tCrB, tCrC);

    // Writeback
    // In-place accumulation is handled by the fragment
}

// ---------------------------------------------------------------------------
// Utility: Convert smem pointer to CuTe tensor with layout
// ---------------------------------------------------------------------------
template <typename T, int Rows, int Cols, typename StrideType = Stride<Int<Cols>, Int<1>>>
CUTE_HOST_DEVICE
auto make_rmem_tensor(T* ptr)
{
    return make_tensor(
        make_gmem_ptr(ptr),
        make_layout(
            make_shape(Int<Rows>{}, Int<Cols>{}),
            StrideType{}
        )
    );
}

// ---------------------------------------------------------------------------
// Shared memory tensor helpers
// ---------------------------------------------------------------------------
template <typename T, int Rows, int Cols>
CUTE_HOST_DEVICE
auto make_smem_tensor(T* smem)
{
    return make_tensor(
        make_smem_ptr(smem),
        make_layout(
            make_shape(Int<Rows>{}, Int<Cols>{}),
            GenRowMajor{}  // Row-major layout in smem
        )
    );
}

}  // namespace cute_flash_attn

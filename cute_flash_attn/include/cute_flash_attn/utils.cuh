#pragma once

#include <cute/tensor.hpp>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace cute_flash_attn {

// ============================================================================
// Kernel Utility Functions
// ============================================================================

using namespace cute;

// ---------------------------------------------------------------------------
// Device: efficient FP16 memory operations
// ---------------------------------------------------------------------------

// Load a vector of fp16 from global memory to register (128-bit = 8xfp16)
CUTE_HOST_DEVICE
inline void load_fp16x8(const half* __restrict__ gmem, half* __restrict__ reg) {
    // Use uint4 for 128-bit load
    const uint4* src = reinterpret_cast<const uint4*>(gmem);
    uint4*       dst = reinterpret_cast<uint4*>(reg);
    *dst = *src;
}

// Store fp16 from register to global memory
CUTE_HOST_DEVICE
inline void store_fp16x8(const half* __restrict__ reg, half* __restrict__ gmem) {
    const uint4* src = reinterpret_cast<const uint4*>(reg);
    uint4*       dst = reinterpret_cast<uint4*>(gmem);
    *dst = *src;
}

// Vectorized fp16 copy within shared memory
CUTE_HOST_DEVICE
inline void smem_copy_fp16x8(half* __restrict__ dst, const half* __restrict__ src) {
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4* s = reinterpret_cast<const uint4*>(src);
    *d = *s;
}

// ---------------------------------------------------------------------------
// Host: CUDA error checking
// ---------------------------------------------------------------------------
#define CUDA_CHECK(err) \
    do { \
        cudaError_t _err = (err); \
        if (_err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(_err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// ---------------------------------------------------------------------------
// Kernel launch parameter calculation
// ---------------------------------------------------------------------------
// NOTE: marked __host__ __device__ because it is used both from host-side
// launch-config helpers AND from inside __global__ kernels (e.g. computing
// num_kv_blocks). A plain "inline" function is host-only and calling it from
// device code causes: "calling a host function from a __global__ function
// is not allowed" — one of the possible root causes of compile failures.
CUTE_HOST_DEVICE
inline int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

// Calculate optimal grid/block dimensions for prefill
struct LaunchConfig {
    dim3 grid;
    dim3 block;
    size_t smem_size;
};

template <typename Config>
LaunchConfig compute_prefill_launch(
    int batch_size,
    int num_heads,
    int seq_len)  // seq_len = 128K
{
    LaunchConfig lc;
    lc.block = dim3(Config::NumWarps * 32);

    // Grid: each block processes Br rows of queries
    int tiles_per_head = ceil_div(seq_len, Config::Br);
    lc.grid = dim3(tiles_per_head, num_heads, batch_size);

    // Dynamic shared memory
    lc.smem_size = sizeof(half) * (
        Config::Br * Config::HeadDim +     // Q tile
        Config::Bc * Config::HeadDim * 2 + // K + V tiles (double buffer)
        Config::Br * Config::Bc +          // S tile
        Config::Br * Config::HeadDim       // O tile (fp32)
    );

    return lc;
}

template <typename Config>
LaunchConfig compute_decode_launch(
    int batch_size,
    int num_heads,
    int kv_len)  // KV cache length = 128K
{
    LaunchConfig lc;
    lc.block = dim3(Config::NumWarps * 32);

    // Decode: one block per head (or split across KV length)
    int kv_tiles_per_head = ceil_div(kv_len, Config::Bc);
    lc.grid = dim3(kv_tiles_per_head, num_heads, batch_size);

    lc.smem_size = sizeof(half) * (
        Config::Br * Config::HeadDim +     // Q
        Config::Bc * Config::HeadDim * 2 + // K + V
        Config::Br * Config::Bc +          // S
        Config::Br * Config::HeadDim       // O (fp32)
    );

    return lc;
}

// ---------------------------------------------------------------------------
// Device: FP16 GEMM building blocks (scalar, non-CuTe fallback)
// ---------------------------------------------------------------------------

// Compute S = Q @ K^T tile: [M, K] x [N, K]^T -> [M, N]
template <int M, int N, int K>
CUTE_HOST_DEVICE
void gemm_qk_tile(
    const half* Q,      // [M, K] row-major
    const half* K,      // [N, K] row-major (transposed internally)
    float* S,           // [M, N] output float
    float scale
) {
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                acc += __half2float(Q[m * K + k]) * __half2float(K[n * K + k]);
            }
            S[m * N + n] = acc * scale;
        }
    }
}

// Compute O += P @ V: [M, N] x [N, K] -> [M, K]
template <int M, int N, int K>
CUTE_HOST_DEVICE
void gemm_pv_tile(
    const half* P,      // [M, N] fp16 probabilities
    const half* V,      // [N, K] fp16 values
    float* O            // [M, K] fp32 accumulator (in-place)
) {
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int k_ = 0; k_ < K; ++k_) {
            float acc = 0.0f;
            #pragma unroll
            for (int n = 0; n < N; ++n) {
                acc += __half2float(P[m * N + n]) * __half2float(V[n * K + k_]);
            }
            O[m * K + k_] += acc;
        }
    }
}

// ---------------------------------------------------------------------------
// Memory fence and synchronization helpers
// ---------------------------------------------------------------------------
// NOTE: these wrap device-only CUDA builtins (__threadfence_block,
// __syncthreads, __syncwarp). They must be __device__-only, NOT
// CUTE_HOST_DEVICE — the host-side compile pass of a __host__ __device__
// function cannot see these builtins and will fail to compile.
__device__ __forceinline__
void smem_fence() {
    __threadfence_block();
}

__device__ __forceinline__
void sync() {
    __syncthreads();
}

__device__ __forceinline__
void sync_warp() {
    __syncwarp();
}

// ---------------------------------------------------------------------------
// Debugging utilities
// ---------------------------------------------------------------------------
#ifdef CUTE_DEBUG
#define DEBUG_PRINT(fmt, ...) \
    if (threadIdx.x == 0 && blockIdx.x == 0) { \
        printf("[CUDA] " fmt "\n", ##__VA_ARGS__); \
    }
#else
#define DEBUG_PRINT(fmt, ...) ((void)0)
#endif

}  // namespace cute_flash_attn

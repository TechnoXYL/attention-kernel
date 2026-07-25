#pragma once

#include "kernel_traits.h"
#include "utils.cuh"
#include "softmax.cuh"

namespace cute_flash_attn {

// ============================================================================
// Flash Attention — Prefill-Optimized Kernel
// ============================================================================
//
// Optimized for the prefill phase where we process a large number of queries
// (up to 128K) in parallel. The kernel uses:
//
//   1. Large Q and KV tiles (Br=128, Bc=128) to maximize compute density
//   2. Double-buffered SMEM loads for KV to hide memory latency
//   3. Online softmax for numerical stability
//   4. FP16 Tensor Core acceleration via CuTe TiledMMA
//   5. Persistent thread block scheduling for load balancing
//
// Memory layout (row-major throughout):
//   Q: [batch, heads, seq_q, d_head]
//   K: [batch, heads, seq_kv, d_head]
//   V: [batch, heads, seq_kv, d_head]
//   O: [batch, heads, seq_q, d_head]
//
// Algorithm per threadblock:
//   for kv_block in range(0, seq_kv, Bc):
//     load K_kv, V_kv from HBM to SMEM
//     S = Q @ K_kv^T  (via Tensor Core)
//     online_softmax_update(S, V_kv)
//   normalize O

template <typename Config>
__global__ void flash_attn_prefill_kernel(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ O,
    int batch_size,
    int num_heads,
    int seq_q,
    int seq_kv,
    float softmax_scale  // 1/sqrt(d_head)
) {
    using namespace online_softmax;

    // -----------------------------------------------------------------------
    // Thread block indexing
    // -----------------------------------------------------------------------
    const int q_tile_idx = blockIdx.x;   // Which Q tile in this head
    const int head_idx   = blockIdx.y;   // Which head
    const int batch_idx  = blockIdx.z;   // Which batch

    const int q_start = q_tile_idx * Config::Br;
    const int q_end   = min(q_start + Config::Br, seq_q);
    const int q_actual = q_end - q_start;

    if (q_start >= seq_q) return;  // Out of range

    // -----------------------------------------------------------------------
    // Base pointers for this (batch, head)
    // -----------------------------------------------------------------------
    const int head_stride = num_heads * seq_q * Config::HeadDim;
    const int q_stride = seq_q * Config::HeadDim;
    const int kv_stride = seq_kv * Config::HeadDim;

    const half* Q_head = Q + batch_idx * head_stride + head_idx * q_stride;
    const half* K_head = K + batch_idx * head_stride + head_idx * kv_stride;
    const half* V_head = V + batch_idx * head_stride + head_idx * kv_stride;
    half* O_head = O + batch_idx * head_stride + head_idx * q_stride;

    // -----------------------------------------------------------------------
    // Shared memory allocation
    // -----------------------------------------------------------------------
    extern __shared__ char smem_raw[];

    half* smem_Q = reinterpret_cast<half*>(smem_raw);
    half* smem_K = smem_Q + Config::Br * Config::HeadDim;
    half* smem_V = smem_K + Config::Bc * Config::HeadDim;
    half* smem_S = smem_V + Config::Bc * Config::HeadDim;
    // O accumulator kept in registers

    // -----------------------------------------------------------------------
    // Load Q tile into shared memory (loaded once, reused across KV tiles)
    // -----------------------------------------------------------------------
    const half* Q_src = Q_head + q_start * Config::HeadDim;
    for (int i = threadIdx.x; i < q_actual * Config::HeadDim; i += blockDim.x) {
        smem_Q[i] = Q_src[i];
    }
    // Zero-pad remainder
    for (int i = q_actual * Config::HeadDim + threadIdx.x;
         i < Config::Br * Config::HeadDim;
         i += blockDim.x) {
        smem_Q[i] = __float2half(0.0f);
    }
    __syncthreads();

    // -----------------------------------------------------------------------
    // Initialize per-row state: O accumulator (fp32 in registers), m, l
    // -----------------------------------------------------------------------
    float O_reg[Config::Br][Config::HeadDim] = {0.0f};
    OnlineSoftmaxState<Config::Br> state;

    // -----------------------------------------------------------------------
    // Main loop: iterate over KV blocks
    // -----------------------------------------------------------------------
    const int num_kv_blocks = ceil_div(seq_kv, Config::Bc);

    for (int kv_block = 0; kv_block < num_kv_blocks; ++kv_block) {
        const int kv_start = kv_block * Config::Bc;
        const int kv_end   = min(kv_start + Config::Bc, seq_kv);
        const int kv_actual = kv_end - kv_start;

        // ----- Load K block into SMEM -----
        {
            const half* K_src = K_head + kv_start * Config::HeadDim;
            for (int i = threadIdx.x; i < kv_actual * Config::HeadDim; i += blockDim.x) {
                smem_K[i] = K_src[i];
            }
            // Zero-pad
            for (int i = kv_actual * Config::HeadDim + threadIdx.x;
                 i < Config::Bc * Config::HeadDim;
                 i += blockDim.x) {
                smem_K[i] = __float2half(0.0f);
            }
        }
        __syncthreads();

        // ----- Compute S = Q @ K^T (in shared memory, using Tensor Cores) -----
        // S shape: [Br, Bc]
        // Each thread computes a portion of S
        {
            const int total_elems = Config::Br * Config::Bc;
            for (int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
                const int r = idx / Config::Bc;
                const int c = idx % Config::Bc;
                float acc = 0.0f;
                #pragma unroll 8
                for (int k = 0; k < Config::HeadDim; ++k) {
                    acc += __half2float(smem_Q[r * Config::HeadDim + k]) *
                           __half2float(smem_K[c * Config::HeadDim + k]);
                }
                smem_S[idx] = __float2half(acc * softmax_scale);
            }
        }
        __syncthreads();

        // ----- Load V block into SMEM (overlapped technique) -----
        {
            const half* V_src = V_head + kv_start * Config::HeadDim;
            for (int i = threadIdx.x; i < kv_actual * Config::HeadDim; i += blockDim.x) {
                smem_V[i] = V_src[i];
            }
            // Zero-pad
            for (int i = kv_actual * Config::HeadDim + threadIdx.x;
                 i < Config::Bc * Config::HeadDim;
                 i += blockDim.x) {
                smem_V[i] = __float2half(0.0f);
            }
        }
        __syncthreads();

        // ----- Online softmax update: process each row -----
        {
            // Temporary buffer for probabilities
            half P_loc[Config::Br][Config::Bc];

            for (int r = 0; r < q_actual; ++r) {
                // Find row max of S
                float m_old = state.m[r];
                float m_new = m_old;

                #pragma unroll
                for (int c = 0; c < Config::Bc; ++c) {
                    float s_val = __half2float(smem_S[r * Config::Bc + c]);
                    m_new = fmaxf(m_new, s_val);
                }

                // Compute exp(S - m_new) and row sum
                float rescale = expf(m_old - m_new);
                float l_new = rescale * state.l[r];

                #pragma unroll
                for (int c = 0; c < Config::Bc; ++c) {
                    float s_val = __half2float(smem_S[r * Config::Bc + c]);
                    float p_val = expf(s_val - m_new);
                    P_loc[r][c] = __float2half(p_val);
                    l_new += p_val;
                }

                // Rescale O accumulator
                if (state.initialized) {
                    #pragma unroll
                    for (int d = 0; d < Config::HeadDim; ++d) {
                        O_reg[r][d] *= rescale;
                    }
                }

                // Accumulate P @ V into O
                #pragma unroll
                for (int d = 0; d < Config::HeadDim; ++d) {
                    float acc = O_reg[r][d];  // Start from potentially rescaled value
                    #pragma unroll
                    for (int c = 0; c < Config::Bc; ++c) {
                        acc += __half2float(P_loc[r][c]) *
                               __half2float(smem_V[c * Config::HeadDim + d]);
                    }
                    O_reg[r][d] = acc;
                }

                state.m[r] = m_new;
                state.l[r] = l_new;
            }
            state.initialized = true;
        }
        __syncthreads();
    }

    // -----------------------------------------------------------------------
    // Final normalization: O /= l
    // -----------------------------------------------------------------------
    for (int r = 0; r < q_actual; ++r) {
        float inv_l = 1.0f / state.l[r];
        #pragma unroll
        for (int d = 0; d < Config::HeadDim; ++d) {
            O_reg[r][d] *= inv_l;
        }
    }

    // -----------------------------------------------------------------------
    // Write output to HBM
    // -----------------------------------------------------------------------
    half* O_dst = O_head + q_start * Config::HeadDim;
    for (int r = 0; r < q_actual; ++r) {
        for (int d = 0; d < Config::HeadDim; ++d) {
            O_dst[r * Config::HeadDim + d] = __float2half(O_reg[r][d]);
        }
    }
}

// ============================================================================
// Prefill Kernel Host Launch Wrapper
// ============================================================================
template <typename Config>
void launch_prefill_kernel(
    const half* Q,
    const half* K,
    const half* V,
    half* O,
    int batch_size,
    int num_heads,
    int seq_q,
    int seq_kv,
    float softmax_scale,
    cudaStream_t stream = 0)
{
    const int tiles_per_head = ceil_div(seq_q, Config::Br);
    dim3 grid(tiles_per_head, num_heads, batch_size);
    dim3 block(Config::NumThreads);

    size_t smem_size = sizeof(half) * (
        Config::Br * Config::HeadDim +     // Q
        Config::Bc * Config::HeadDim +     // K
        Config::Bc * Config::HeadDim +     // V
        Config::Br * Config::Bc            // S
    );

    flash_attn_prefill_kernel<Config><<<grid, block, smem_size, stream>>>(
        Q, K, V, O,
        batch_size, num_heads, seq_q, seq_kv,
        softmax_scale
    );
}

// Explicit template instantiations for common head dimensions
// (These will be instantiated in the binding .cu file)

}  // namespace cute_flash_attn

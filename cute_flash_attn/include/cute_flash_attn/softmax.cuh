#pragma once

#include <cute/tensor.hpp>
#include <cuda_fp16.h>
#include <cmath>

namespace cute_flash_attn {

// ============================================================================
// Online Softmax — Numerically Stable Incremental Softmax for Flash Attention
// ============================================================================
//
// Standard softmax requires two passes: exp then divide by sum.
// Online softmax does it incrementally, block by block, maintaining:
//   m_i = running max of scores (for numerical stability)
//   l_i = running sum of exp(scores - m_i)
//
// Algorithm per row:
//   For each block j:
//     m_new = max(m_old, rowmax(S_block))
//     P_block = exp(S_block - m_new)
//     l_new = exp(m_old - m_new) * l_old + rowsum(P_block)
//     O = diag(exp(m_old - m_new)) * O + P_block @ V_block
//     m_old = m_new, l_old = l_new

namespace online_softmax {

// ---------------------------------------------------------------------------
// Device function: apply online softmax rescaling for a single row
// ---------------------------------------------------------------------------
template <int Dim>
struct OnlineSoftmaxState {
    float m[Dim];   // Running max (initialized to -inf)
    float l[Dim];   // Running sum (initialized to 0)
    bool  initialized;

    CUTE_HOST_DEVICE
    OnlineSoftmaxState() : initialized(false) {
        #pragma unroll
        for (int i = 0; i < Dim; ++i) {
            m[i] = -INFINITY;
            l[i] = 0.0f;
        }
    }
};

// ---------------------------------------------------------------------------
// Update online softmax state for one block of attention scores
//
// Parameters:
//   state:   The running state (m, l) — updated in-place
//   S:       Attention score block [Rows x Cols] in fp16
//   P_out:   Output: exp-normalized probabilities [Rows x Cols] in fp16 (row-wise)
//   O:       Output accumulator [Rows x D] in fp32 — rescaled in-place
//   V:       Value block [Cols x D] in fp16
//   scale:   Precomputed 1/sqrt(d) for stability
//   block_id: Which KV block this is (0 = first block, for initialization)
// ---------------------------------------------------------------------------
template <int Rows, int Cols, int D>
CUTE_HOST_DEVICE
void update_block(
    OnlineSoftmaxState<Rows>& state,
    const half* S,          // [Rows, Cols] — attention scores for this block
    half*       P_out,      // [Rows, Cols] — output softmax probs
    float*      O,          // [Rows, D] — output accumulator (fp32 for precision)
    const half* V,          // [Cols, D] — value block
    float       scale)      // 1/sqrt(d_head)
{
    // Fused operation: compute max, exp, rescale, accumulate
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        // --- Step 1: Find row maximum ---
        float m_old = state.m[r];
        float m_new = m_old;

        #pragma unroll
        for (int c = 0; c < Cols; ++c) {
            float s_val = __half2float(S[r * Cols + c]) * scale;
            m_new = fmaxf(m_new, s_val);
        }

        // --- Step 2: Compute exp(s - m_new) and row sum ---
        float l_new = expf(m_old - m_new) * state.l[r];

        #pragma unroll
        for (int c = 0; c < Cols; ++c) {
            float s_val = __half2float(S[r * Cols + c]) * scale;
            float p_val = expf(s_val - m_new);
            P_out[r * Cols + c] = __float2half(p_val);
            l_new += p_val;
        }

        // --- Step 3: Rescale existing O accumulator ---
        float rescale = expf(m_old - m_new);
        if (state.initialized) {
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                O[r * D + d] *= rescale;
            }
        }

        // --- Step 4: Accumulate P @ V into O ---
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < Cols; ++c) {
                float p_val = __half2float(P_out[r * Cols + c]);
                float v_val = __half2float(V[c * D + d]);
                acc += p_val * v_val;
            }
            O[r * D + d] += acc;
        }

        // --- Step 5: Update state ---
        state.m[r] = m_new;
        state.l[r] = l_new;
    }
    state.initialized = true;
}

// ---------------------------------------------------------------------------
// Finalize: divide O by l (the row-wise denominator)
// ---------------------------------------------------------------------------
template <int Rows, int D>
CUTE_HOST_DEVICE
void finalize(
    const OnlineSoftmaxState<Rows>& state,
    float* O)  // [Rows, D] — in-place normalization
{
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float inv_l = 1.0f / state.l[r];
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            O[r * D + d] *= inv_l;
        }
    }
}

// ---------------------------------------------------------------------------
// Warp-level reduction for efficient row-wise max and sum
// ---------------------------------------------------------------------------
// NOTE: __shfl_down_sync is a device-only builtin. These must be
// __device__-only (not CUTE_HOST_DEVICE), otherwise the host compile pass
// fails.
__device__ __forceinline__
float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

__device__ __forceinline__
float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

}  // namespace online_softmax

// ============================================================================
// Vectorized softmax for small tile usage in decode kernels
// ============================================================================
template <int Cols>
CUTE_HOST_DEVICE
void online_softmax_vec(
    half* scores,        // [Cols] — attention scores (modified in-place)
    float& m_state,      // Running max (updated)
    float& l_state,      // Running sum (updated)
    float* O_acc,        // [D] — output accumulator (updated, requires D as param)
    const half* V,       // [Cols, D] — values
    int D,               // Head dimension
    float scale
) {
    // Find max
    float m_new = m_state;
    #pragma unroll
    for (int c = 0; c < Cols; ++c) {
        float s = __half2float(scores[c]) * scale;
        m_new = fmaxf(m_new, s);
    }

    // Compute exp and sum
    float l_new = expf(m_state - m_new) * l_state;
    half probs[Cols];
    #pragma unroll
    for (int c = 0; c < Cols; ++c) {
        float s = __half2float(scores[c]) * scale;
        float p = expf(s - m_new);
        probs[c] = __float2half(p);
        l_new += p;
    }

    // Rescale O
    float rescale = expf(m_state - m_new);
    for (int d = 0; d < D; ++d) {
        O_acc[d] *= rescale;
    }

    // Accumulate P @ V
    #pragma unroll
    for (int c = 0; c < Cols; ++c) {
        float p_val = __half2float(probs[c]);
        for (int d = 0; d < D; ++d) {
            O_acc[d] += p_val * __half2float(V[c * D + d]);
        }
    }

    // Update state
    m_state = m_new;
    l_state = l_new;
}

}  // namespace cute_flash_attn

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>

// Include CuTe kernel headers
#include "cute_flash_attn/kernel_traits.h"
#include "cute_flash_attn/flash_attn_prefill.cuh"
#include "cute_flash_attn/flash_attn_decode.cuh"

using namespace cute_flash_attn;

// ============================================================================
// Helper: Convert PyTorch tensors to half* pointers and validate
// ============================================================================
struct AttentionParams {
    half* Q;
    half* K;
    half* V;
    half* O;
    int   batch_size;
    int   num_heads;
    int   seq_q;
    int   seq_kv;
    int   head_dim;
    float softmax_scale;
};

static AttentionParams validate_and_extract(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor O)
{
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda() && O.is_cuda(),
                "All tensors must be on CUDA");
    TORCH_CHECK(Q.dtype() == torch::kFloat16, "Q must be float16");
    TORCH_CHECK(K.dtype() == torch::kFloat16, "K must be float16");
    TORCH_CHECK(V.dtype() == torch::kFloat16, "V must be float16");
    TORCH_CHECK(O.dtype() == torch::kFloat16, "O must be float16");

    // Q: [batch, heads, seq_q, head_dim]
    // K: [batch, heads, seq_kv, head_dim]
    // V: [batch, heads, seq_kv, head_dim]
    TORCH_CHECK(Q.dim() == 4, "Q must be 4D: [batch, heads, seq_q, head_dim]");
    TORCH_CHECK(K.dim() == 4, "K must be 4D");
    TORCH_CHECK(V.dim() == 4, "V must be 4D");
    TORCH_CHECK(O.dim() == 4, "O must be 4D");

    TORCH_CHECK(Q.size(0) == K.size(0) && Q.size(0) == V.size(0),
                "Batch size mismatch");
    TORCH_CHECK(Q.size(1) == K.size(1) && Q.size(1) == V.size(1),
                "Num heads mismatch");
    TORCH_CHECK(K.size(2) == V.size(2), "KV seq length mismatch");
    TORCH_CHECK(Q.size(3) == K.size(3) && Q.size(3) == V.size(3),
                "Head dim mismatch");

    // Ensure contiguous
    Q = Q.contiguous();
    K = K.contiguous();
    V = V.contiguous();
    O = O.contiguous();

    AttentionParams p;
    p.Q = reinterpret_cast<half*>(Q.data_ptr());
    p.K = reinterpret_cast<half*>(K.data_ptr());
    p.V = reinterpret_cast<half*>(V.data_ptr());
    p.O = reinterpret_cast<half*>(O.data_ptr());
    p.batch_size = Q.size(0);
    p.num_heads = Q.size(1);
    p.seq_q = Q.size(2);
    p.seq_kv = K.size(2);
    p.head_dim = Q.size(3);
    p.softmax_scale = 1.0f / std::sqrt(static_cast<float>(p.head_dim));

    return p;
}

// ============================================================================
// Select template configuration based on head dimension
// ============================================================================
template <Phase phase>
auto select_config(int head_dim) -> void* {
    // We dispatch to the appropriate template instantiation at compile time.
    // At runtime, we select based on head_dim.
    // For simplicity, we support common head dims: 64, 128.
    // The actual dispatch is done via if/else below.
    return nullptr;  // Type erasure handled in launchers
}

// ============================================================================
// Prefill forward: Q shape [B, H, S, D], KV shape [B, H, S, D]
// ============================================================================
torch::Tensor flash_attn_prefill(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V)
{
    const at::cuda::CUDAGuard device_guard(Q.device());
    auto O = torch::empty_like(Q);

    auto params = validate_and_extract(Q, K, V, O);

    // Dispatch based on head_dim (common values)
    using Sm80 = cutlass::arch::Sm80;
    const int head_dim = params.head_dim;
    const int seq_q = params.seq_q;
    const int seq_kv = params.seq_kv;

    if (head_dim == 64) {
        using Config = KernelConfig<64, Phase::Prefill, Sm80>;
        launch_prefill_kernel<Config>(
            params.Q, params.K, params.V, params.O,
            params.batch_size, params.num_heads,
            seq_q, seq_kv, params.softmax_scale
        );
    } else if (head_dim == 128) {
        using Config = KernelConfig<128, Phase::Prefill, Sm80>;
        launch_prefill_kernel<Config>(
            params.Q, params.K, params.V, params.O,
            params.batch_size, params.num_heads,
            seq_q, seq_kv, params.softmax_scale
        );
    } else if (head_dim == 80) {
        using Config = KernelConfig<80, Phase::Prefill, Sm80>;
        launch_prefill_kernel<Config>(
            params.Q, params.K, params.V, params.O,
            params.batch_size, params.num_heads,
            seq_q, seq_kv, params.softmax_scale
        );
    } else if (head_dim == 256) {
        using Config = KernelConfig<256, Phase::Prefill, Sm80>;
        launch_prefill_kernel<Config>(
            params.Q, params.K, params.V, params.O,
            params.batch_size, params.num_heads,
            seq_q, seq_kv, params.softmax_scale
        );
    } else {
        TORCH_CHECK(false, "Unsupported head_dim: ", head_dim,
                    ". Supported: 64, 80, 128, 256");
    }

    return O;
}

// ============================================================================
// Decode forward: Q shape [B, H, 1, D], KV shape [B, H, S, D]
// ============================================================================
torch::Tensor flash_attn_decode(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V)
{
    const at::cuda::CUDAGuard device_guard(Q.device());
    auto O = torch::empty_like(Q);

    auto params = validate_and_extract(Q, K, V, O);

    TORCH_CHECK(params.seq_q == 1 || params.seq_q <= 16,
                "Decode expects seq_q=1 (or small batch), got ", params.seq_q);

    using Sm80 = cutlass::arch::Sm80;
    const int head_dim = params.head_dim;
    const int seq_kv = params.seq_kv;

    if (head_dim == 64) {
        using Config = KernelConfig<64, Phase::Decode, Sm80>;
        launch_decode_kernel<Config>(
            params.Q, params.K, params.V, params.O,
            params.batch_size, params.num_heads,
            seq_kv, params.softmax_scale
        );
    } else if (head_dim == 128) {
        using Config = KernelConfig<128, Phase::Decode, Sm80>;
        launch_decode_kernel<Config>(
            params.Q, params.K, params.V, params.O,
            params.batch_size, params.num_heads,
            seq_kv, params.softmax_scale
        );
    } else if (head_dim == 80) {
        using Config = KernelConfig<80, Phase::Decode, Sm80>;
        launch_decode_kernel<Config>(
            params.Q, params.K, params.V, params.O,
            params.batch_size, params.num_heads,
            seq_kv, params.softmax_scale
        );
    } else if (head_dim == 256) {
        using Config = KernelConfig<256, Phase::Decode, Sm80>;
        launch_decode_kernel<Config>(
            params.Q, params.K, params.V, params.O,
            params.batch_size, params.num_heads,
            seq_kv, params.softmax_scale
        );
    } else {
        TORCH_CHECK(false, "Unsupported head_dim");
    }

    return O;
}

// ============================================================================
// Combined forward: auto-detect prefill vs decode based on seq_q
// ============================================================================
torch::Tensor flash_attn_forward(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V)
{
    if (Q.size(2) == 1) {
        return flash_attn_decode(Q, K, V);
    } else {
        return flash_attn_prefill(Q, K, V);
    }
}

// ============================================================================
// PyTorch module registration
// ============================================================================
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flash_attn_prefill", &flash_attn_prefill,
          "Flash Attention Prefill (CuTe)");
    m.def("flash_attn_decode",  &flash_attn_decode,
          "Flash Attention Decode (CuTe)");
    m.def("flash_attn_forward", &flash_attn_forward,
          "Flash Attention Forward (auto-detect phase)");
}

"""
cute_flash_attn — NVIDIA CuTe DSL 实现的 Flash Attention Kernel

支持 128K 上下文下的 Prefill / Decode 双阶段优化。

Usage:
    import cute_flash_attn

    # Prefill: seq_q = 128K, seq_kv = 128K
    O = cute_flash_attn.flash_attn_prefill(Q, K, V)

    # Decode: seq_q = 1, seq_kv = 128K
    O = cute_flash_attn.flash_attn_decode(Q, K, V)

    # Auto-detect phase
    O = cute_flash_attn.flash_attn_forward(Q, K, V)
"""

from cute_flash_attn import (
    flash_attn_prefill,
    flash_attn_decode,
    flash_attn_forward,
)

__all__ = [
    "flash_attn_prefill",
    "flash_attn_decode",
    "flash_attn_forward",
]

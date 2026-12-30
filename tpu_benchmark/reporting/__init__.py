"""Render benchmark definitions and verified measurements."""

FAMILY_NAMES = {
    "gemm": "Matrix multiplication (GEMM)",
    "rmsnorm": "RMSNorm",
    "ffn": "SwiGLU feed-forward network",
    "gqa_prefill": "GQA prefill",
    "paged_decode": "Paged GQA decode",
    "gdn": "Gated Delta Network (GDN) recurrence",
    "moe": "Mixture of experts (MoE)",
    "w4a16": "W4A16 matrix multiplication",
    "conv2d": "2D convolution (Conv2D)",
    "mla_decode": "MLA decode",
    "csa_decode": "Compressed sparse attention (CSA) decode",
    "msa_prefill": "MiniMax Sparse Attention (MSA) prefill",
    "mhc": "mHC residual mixing",
    "add_rmsnorm": "Residual addition and RMSNorm",
    "row_gather": "Row gather",
}

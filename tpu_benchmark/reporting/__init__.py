"""Render benchmark definitions and verified receipts."""

FAMILY_NAMES = {
    "gemm": "GEMM",
    "rmsnorm": "RMSNorm",
    "ffn": "SwiGLU FFN",
    "gqa_prefill": "GQA prefill",
    "paged_decode": "Paged GQA decode",
    "gdn": "GDN",
    "moe": "MoE",
    "w4a16": "W4A16",
    "conv2d": "Conv2D",
    "mla_decode": "MLA decode",
    "csa_decode": "CSA-style decode",
    "msa_prefill": "MSA-style prefill",
    "mhc": "mHC mixing",
    "add_rmsnorm": "Add + RMSNorm",
    "row_gather": "Row gather",
}

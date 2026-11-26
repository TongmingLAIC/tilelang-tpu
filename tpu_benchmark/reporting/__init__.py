"""Render benchmark definitions and verified receipts."""

FAMILY_NAMES = {
    "gemm": "矩阵乘法（GEMM）",
    "rmsnorm": "RMSNorm",
    "ffn": "SwiGLU 前馈网络",
    "gqa_prefill": "GQA 预填充",
    "paged_decode": "分页缓存 GQA 解码",
    "gdn": "GDN 状态递推",
    "moe": "混合专家（MoE）",
    "w4a16": "W4A16 量化矩阵乘法",
    "conv2d": "二维卷积（Conv2D）",
    "mla_decode": "MLA 解码",
    "csa_decode": "压缩缓存稀疏解码（CSA）",
    "msa_prefill": "分块稀疏注意力（MSA）",
    "mhc": "mHC 残差混合",
    "add_rmsnorm": "残差相加与 RMSNorm",
    "row_gather": "按索引取行",
}

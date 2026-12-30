"""Stable row selection shared by device-side routing and sparse attention."""
import tilelang.language as T


def workspace_width(length):
    return max(32, 1 << (int(length) - 1).bit_length())


@T.macro
def row_topk(values, indices, src, k, descending, rows, length):
    w0 = T.alloc_shared((rows, workspace_width(length)), "uint32")
    w1 = T.alloc_shared((rows, workspace_width(length)), "uint32")
    w2 = T.alloc_shared((rows, workspace_width(length)), "uint32")
    w3 = T.alloc_shared((rows, workspace_width(length)), "uint32")
    w4 = T.alloc_shared((rows, workspace_width(length)), "uint32")
    w5 = T.alloc_shared((rows, workspace_width(length)), "uint32")
    w6 = T.alloc_shared((rows, workspace_width(length)), "uint32")
    w7 = T.alloc_shared((rows, workspace_width(length)), "uint16")
    T.ppl_topk(
        values, indices, src, k, descending, length, workspace=(w0, w1, w2, w3, w4, w5, w6, w7))

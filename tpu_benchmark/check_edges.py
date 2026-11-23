"""Isolated device-backed tests for operator semantics beyond random inputs."""
import argparse
import json

import torch
from tilelang.jit.tpu_cmodel import require_private_cmodel

from .operators import Engine, run_operator
from .operators.gather import gather
from .operators.reference import fixtures, reference

DIAGNOSTICS = {
    "gdn": ("gdn", "bf16_state_fp32", dict(B=2, T=4, Hk=1, Hv=2, Dk=16, Dv=7)),
    "paged": ("paged_decode", "fp16", dict(Hq=4, Hkv=2, D=16, P=4, lengths=[3, 9], locality="scrambled")),
    "csa": ("csa_decode", "bf16", dict(H=4, D=16, Hi=3, Di=16, C=17, S=2, K=4, W=4,
                                    mode="reindex", locality="uniform", A=10)),
    "msa": ("msa_prefill", "bf16", dict(Lq=4, Lk=13, Hq=4, Hkv=2, D=16, Di=8, S=4, K=2)),
    "packed": ("w4a16", "fp16_w4", dict(M=5, N=23, K=35, G=32)),
}


def case(name):
    family, precision, shape = DIAGNOSTICS[name]
    row = {"id": name, "precision": precision, "shape": shape}
    return shape, fixtures(family, row, "edge-v1", 73)


def check_rv(engine):
    s, x = case("packed")
    original = run_operator(engine, "w4a16", s, x)["y"]
    x["packed"][:, -1] ^= 240
    torch.testing.assert_close(run_operator(engine, "w4a16", s, x)["y"], original, rtol=0, atol=0)
    table = torch.arange(16, dtype=torch.float32).view(4, 4).bfloat16()
    indices = torch.tensor([3, 0, 3, 1], dtype=torch.int32)
    torch.testing.assert_close(gather(engine, table, indices), table[indices.long()], rtol=0, atol=0)
    try:
        gather(engine, table, torch.tensor([4]))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid row index accepted")
    return ["odd_packed_k_tail", "gather_repeated_and_invalid_rows"]


def check_tpukernel(engine):
    passed = []
    s, x = case("gdn")
    whole = run_operator(engine, "gdn", s, x)
    split_at = s["T"] // 2
    split_shape = dict(s, T=split_at)
    keys = ("q", "k", "v", "alpha", "beta")
    first = run_operator(engine, "gdn", split_shape,
                         dict(x, **{key: x[key][:, :split_at] for key in keys}))
    rest = {key: x[key][:, split_at:] for key in keys}
    last = run_operator(engine, "gdn", dict(s, T=s["T"] - split_at),
                        dict(x, **rest, initial=first["state"]))
    torch.testing.assert_close(torch.cat((first["o"], last["o"]), 1), whole["o"], rtol=0, atol=0)
    torch.testing.assert_close(last["state"], whole["state"], rtol=0, atol=0)
    passed.append("gdn_state_reentry")

    s, x = case("paged")
    original = run_operator(engine, "paged_decode", s, x)["o"]
    for request, length in enumerate(x["lengths"].tolist()):
        page = int(x["pages"][request, (length - 1) // s["P"]])
        tail = length % s["P"]
        if tail:
            x["v"][page, tail:] = -0.75
            x["k"][page, tail:] = -0.75
    torch.testing.assert_close(run_operator(engine, "paged_decode", s, x)["o"], original, rtol=0, atol=0)
    x["pages"][0, 0] = -1
    try:
        run_operator(engine, "paged_decode", s, x)
    except ValueError as exc:
        if str(exc) != "valid token maps to an invalid page":
            raise
    else:
        raise AssertionError("invalid page accepted")
    passed.append("paged_tail_and_invalid_page")

    s, x = case("csa")
    x["qi"].zero_()
    actual = run_operator(engine, "csa_decode", s, x)
    expected = reference("csa_decode", s, x)
    torch.testing.assert_close(actual["indices"], x["ids"].sort().values[:s["K"]])
    torch.testing.assert_close(actual["o"], expected["o"], rtol=0.03, atol=0.008)
    passed.append("csa_unsorted_candidate_ties")

    s, x = case("msa")
    earlier = run_operator(engine, "msa_prefill", s, x)
    x["ki"][-1].fill_(8)
    x["v"][:, -1].fill_(4)
    actual = run_operator(engine, "msa_prefill", s, x)
    expected = reference("msa_prefill", s, x)
    torch.testing.assert_close(actual["o"][:, :-1], earlier["o"][:, :-1], rtol=0, atol=0)
    torch.testing.assert_close(actual["indices"][:-1], earlier["indices"][:-1], rtol=0, atol=0)
    torch.testing.assert_close(actual["indices"], expected["indices"], rtol=0, atol=0)
    torch.testing.assert_close(actual["o"], expected["o"], rtol=0.03, atol=0.008)
    passed.append("msa_future_block")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("rv", "tpukernel"))
    args = parser.parse_args()
    require_private_cmodel()
    torch.set_num_threads(1)
    engine = Engine("cmodel", args.backend)
    passed = check_rv(engine) if args.backend == "rv" else check_tpukernel(engine)
    print("EDGE_RESULT " + json.dumps({"model": args.backend, "passed": passed,
                                       "sources": engine.source_hashes()}))


if __name__ == "__main__":
    main()

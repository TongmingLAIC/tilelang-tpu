"""Isolated device-backed tests for operator semantics beyond random inputs."""
import argparse
import json
from math import log

import torch
from tilelang.jit.tpu_cmodel import require_private_cmodel

from .operators import Engine, run_operator
from .operators.gather import gather
from .operators.reference import fixtures, reference

DIAGNOSTICS = {
    "gdn": ("gdn", "bf16_state_fp32", dict(B=2, T=4, Hk=1, Hv=2, Dk=16, Dv=7)),
    "paged": ("paged_decode", "fp16",
              dict(Hq=4, Hkv=2, D=16, P=4, lengths=[3, 9], locality="scrambled")),
    "decode_small_weights": ("paged_decode", "fp16",
                             dict(Hq=2, Hkv=1, D=16, P=16, lengths=[513], locality="scrambled")),
    "prefill_small_weights": ("gqa_prefill", "fp16",
                              dict(Hq=2, Hkv=1, D=16, Lq=3, Lk=513, mask="causal_suffix")),
    "conv":
        ("conv2d", "fp16", dict(B=2, Ci=6, Co=10, H=5, W=7, R=3, S=3, stride=1, pad=1, groups=2)),
    "csa": ("csa_decode", "bf16",
            dict(
                H=4,
                D=16,
                Hi=3,
                Di=16,
                C=17,
                S=2,
                K=4,
                W=4,
                mode="reindex",
                locality="uniform",
                A=10)),
    "msa": ("msa_prefill", "bf16", dict(Lq=4, Lk=13, Hq=4, Hkv=2, D=16, Di=8, S=4, K=2)),
    "msa_local": ("msa_prefill", "bf16", dict(Lq=1, Lk=9, Hq=4, Hkv=2, D=16, Di=8, S=4, K=2)),
    "mhc": ("mhc", "bf16", dict(T=3, D=33, S=4)),
    "add_rmsnorm": ("add_rmsnorm", "bf16", dict(M=3, D=35, epsilon=1e-5)),
    "packed": ("w4a16", "fp16_w4", dict(M=5, N=23, K=35, G=32)),
}


def case(name):
    family, precision, shape = DIAGNOSTICS[name]
    row = {"id": name, "precision": precision, "shape": shape}
    return shape, fixtures(family, row, "edge-v1", 73)


def check_indexing(engine):
    s, x = case("packed")
    original = run_operator(engine, "w4a16", s, x)["y"]
    x["packed"][:, -1] ^= 240
    torch.testing.assert_close(run_operator(engine, "w4a16", s, x)["y"], original, rtol=0, atol=0)
    table = torch.arange(16, dtype=torch.float32).view(4, 4).bfloat16()
    indices = torch.tensor([3, 0, 3, 1], dtype=torch.int32)
    torch.testing.assert_close(
        gather(engine, table, indices), table[indices.long()], rtol=0, atol=0)
    try:
        gather(engine, table, torch.tensor([4]))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid row index accepted")
    return ["odd_packed_k_tail", "gather_repeated_and_invalid_rows"]


def check_small_probabilities(engine):
    # exp(-18) rounds to zero in FP16, but the other values collectively
    # contribute about 0.008. Include a partial second tile and a causal tail.
    for name in ("decode_small_weights", "prefill_small_weights"):
        family = DIAGNOSTICS[name][0]
        s, x = case(name)
        x["q"].zero_()
        x["q"][..., 0] = 4
        x["k"].zero_()
        first = int(x["pages"][0, 0]) if "pages" in x else 0
        # The second case reaches the smallest positive FP16 output. A fixed
        # scale on the rounding residual would still lose this contribution.
        for gap, value in ((18, 1024), (34, 65504)):
            x["k"][..., 0] = -gap
            x["v"].fill_(value)
            x["k"][first, 0].zero_()
            x["v"][first, 0].zero_()
            expected = reference(family, s, x)["o"]
            actual = run_operator(engine, family, s, x)["o"]
            assert expected.min() > 0
            torch.testing.assert_close(actual, expected, rtol=0.02, atol=0)


def check_input_layouts(engine):
    for name, keys in (("conv", ("x", "w")), ("paged", ("q", "k", "v")), ("prefill_small_weights",
                                                                          ("q",)),
                       ("msa", ("q", "k", "v", "qi")), ("gdn", ("initial",)), ("mhc", ("x", "r"))):
        family = DIAGNOSTICS[name][0]
        s, x = case(name)
        expected = run_operator(engine, family, s, x)
        for key in keys:
            value = x[key]
            if name == "conv":
                x[key] = value.contiguous(memory_format=torch.channels_last)
            else:
                x[key] = value.transpose(0, 1).contiguous().transpose(0, 1)
            assert not x[key].is_contiguous()
        actual = run_operator(engine, family, s, x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def check_state_and_attention(engine):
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
    torch.testing.assert_close(
        run_operator(engine, "paged_decode", s, x)["o"], original, rtol=0, atol=0)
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
    x["q"].zero_()
    x["cache"].fill_(1)
    x["local"].fill_(1)
    x["sink"] = torch.full((s["H"],), log(s["K"] + s["W"]))
    actual = run_operator(engine, "csa_decode", s, x)
    expected = reference("csa_decode", s, x)
    torch.testing.assert_close(actual["indices"], x["ids"].sort().values[:s["K"]])
    torch.testing.assert_close(actual["o"], expected["o"], rtol=0.03, atol=0.008)
    torch.testing.assert_close(
        actual["o"], torch.full_like(actual["o"], 0.5), rtol=0.03, atol=0.008)
    x["qi"][:, 0] = 1
    x["ki"][:, 0] = torch.arange(s["C"])
    ranked = run_operator(engine, "csa_decode", s, x)
    torch.testing.assert_close(ranked["indices"], x["ids"].sort().values[-s["K"]:])
    passed.append("csa_sink_and_position_order")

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


def check_msa_local_block(engine):
    s, x = case("msa_local")
    x["qi"].fill_(1)
    x["ki"][:8].fill_(1)
    x["ki"][8:].zero_()
    x["q"].zero_()
    x["v"][:, :4].fill_(1)
    x["v"][:, 4:8].fill_(3)
    x["v"][:, 8:].fill_(5)

    # The local block has the lowest score. Unused slots follow the selected IDs.
    checks = ((1, [2], 5.0), (2, [0, 2], 1.8), (4, [0, 1, 2, -1], 21 / 9))
    for count, chosen, value in checks:
        shape = dict(s, K=count)
        ids = torch.tensor(chosen, dtype=torch.int32).expand(s["Lq"], s["Hkv"], count)
        expected = torch.full_like(x["q"], value)
        for output in (run_operator(engine, "msa_prefill", shape,
                                    x), reference("msa_prefill", shape, x)):
            torch.testing.assert_close(output["indices"], ids, rtol=0, atol=0)
            torch.testing.assert_close(output["o"], expected, rtol=0.03, atol=0.008)


def check_mhc_coefficients(engine):
    s, x = case("mhc")
    ones = torch.ones((s["T"], s["S"]), dtype=torch.float32)
    assert (x["r"] >= 0).all()
    torch.testing.assert_close(x["r"].sum(dim=-1), ones, rtol=0, atol=2e-6)
    torch.testing.assert_close(x["r"].sum(dim=-2), ones, rtol=0, atol=2e-6)
    actual = run_operator(engine, "mhc", s, x)
    expected = reference("mhc", s, x)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0.03, atol=0.008)
    # A nonsymmetric permutation sends input stream j to output stream j + 1.
    permutation = torch.eye(s["S"]).roll(1, dims=1)
    x["r"] = permutation.expand(s["T"], -1, -1).contiguous()
    x["b"].zero_()
    expected = x["x"].roll(1, dims=1)
    actual = run_operator(engine, "mhc", s, x)
    torch.testing.assert_close(actual["y"], expected, rtol=0, atol=0)
    torch.testing.assert_close(reference("mhc", s, x)["y"], expected, rtol=0, atol=0)


def check_add_rmsnorm(engine):
    s, x = case("add_rmsnorm")
    residual = x["x"].float() + x["residual"].float()
    expected = torch.nn.functional.rms_norm(residual, (s["D"],), x["w"].float(), s["epsilon"])
    actual = run_operator(engine, "add_rmsnorm", s, x)
    torch.testing.assert_close(actual["y"], expected.bfloat16(), rtol=0.03, atol=0.008)
    torch.testing.assert_close(actual["residual_out"], residual.bfloat16(), rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("rv", "tpukernel"))
    args = parser.parse_args()
    require_private_cmodel()
    torch.set_num_threads(1)
    engine = Engine("cmodel", args.backend)
    check_msa_local_block(engine)
    check_mhc_coefficients(engine)
    check_add_rmsnorm(engine)
    check_small_probabilities(engine)
    check_input_layouts(engine)
    passed = [
        "msa_local_block", "mhc_coefficients", "add_rmsnorm_outputs", "small_probabilities",
        "input_layouts", *check_indexing(engine), *check_state_and_attention(engine)
    ]
    print("EDGE_RESULT " + json.dumps({
        "model": args.backend,
        "passed": passed,
        "sources": engine.source_hashes()
    }))


if __name__ == "__main__":
    main()

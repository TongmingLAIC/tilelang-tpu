"""Validate externally produced output tensors before admitting timing."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np

from .catalog import WORKLOADS, definitions, workloads

TOLERANCES = {
    "fp16": (0.002, 0.02),
    "bf16": (0.008, 0.03),
    "fp32": (2e-5, 2e-4),
    "fp32_rmsnorm": (2e-5, 2e-4),
    "fp32_gdn": (1e-4, 1e-3),
}
DTYPES = {
    "fp16": np.dtype("<f2"),
    "bf16": np.dtype("<u2"),
    "fp32": np.dtype("<f4"),
    "fp32_rmsnorm": np.dtype("<f4"),
    "fp32_gdn": np.dtype("<f4"),
    "int32": np.dtype("<i4")
}
NRMSE_LIMIT = 0.02


def output_contract(family, case):
    shape = case["shape"].copy()
    if "lengths" in shape:
        shape["B"] = len(shape["lengths"])
    if family == "conv2d":
        for dim, kernel, out in (("H", "R", "OH"), ("W", "S", "OW")):
            shape[out] = (shape[dim] + 2 * shape["pad"] - shape[kernel]) // shape["stride"] + 1
    precision = case["precision"]
    precision = {"bf16_state_fp32": "bf16", "fp16_w4": "fp16"}.get(precision, precision)
    if precision == "fp32" and family in {"rmsnorm", "gdn"}:
        precision = f"fp32_{family}"
    types = {"indices": "int32", "state": "fp32_gdn"}
    return {
        name: (tuple(shape[axis] for axis in axes.split()), types.get(name, precision))
        for name, axes in definitions()["families"][family]["outputs"].items()
    }


def values(array, precision):
    if precision == "bf16":
        return (array.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return array.astype(np.float64)


def compare(want, got, shape, dtype, *, exact=False):
    if want.shape != shape or want.dtype != DTYPES[dtype]:
        raise ValueError("reference output mismatches the frozen tensor contract")
    reasons = []
    if got.shape != shape:
        reasons.append("shape")
    if got.dtype != DTYPES[dtype]:
        reasons.append("dtype")
    if reasons:
        return dict(passed=False, reasons=reasons)
    if exact and want.dtype.kind == "f":
        bits = np.dtype(f"<u{want.dtype.itemsize}")
        want, got = want.view(bits), got.view(bits)
    if dtype == "int32" or exact:
        mismatches = int(np.count_nonzero(want != got))
        return dict(
            passed=not mismatches,
            reasons=["exact_values"] if mismatches else [],
            mismatched_elements=mismatches)

    ref = values(want, dtype)
    val = values(got, dtype)
    if not np.isfinite(ref).all():
        raise ValueError("nonfinite reference output")
    if not np.isfinite(val).all():
        return dict(passed=False, reasons=["nonfinite"])
    atol, rtol = TOLERANCES[dtype]
    error = np.abs(val - ref)
    bad = int(np.count_nonzero(error > atol + rtol * np.abs(ref)))
    rms = float(np.sqrt(np.mean(ref**2)))
    nrmse = float(np.sqrt(np.mean(error**2))) / rms if rms else None
    if bad:
        reasons.append("elementwise_error")
    if nrmse is not None and nrmse > NRMSE_LIMIT:
        reasons.append("tensor_nrmse")
    return dict(
        passed=not reasons,
        reasons=reasons,
        error_elements=bad,
        atol=atol,
        rtol=rtol,
        max_abs_error=float(error.max()),
        reference_rms=rms,
        nrmse=nrmse)


def verify(contract, reference, candidate, *, exact=False):
    if set(reference.files) != set(contract) or len(reference.files) != len(contract):
        raise ValueError("reference output names mismatch the frozen tensor contract")
    if set(candidate.files) != set(contract) or len(candidate.files) != len(contract):
        return dict(
            passed=False,
            reason="output_names",
            expected=sorted(contract),
            candidate=sorted(candidate.files))
    outputs = {
        name: compare(reference[name], candidate[name], shape, dtype, exact=exact)
        for name, (shape, dtype) in contract.items()
    }
    return dict(passed=all(result["passed"] for result in outputs.values()), outputs=outputs)


def audit(candidate_path, reference_path, manifest_path, case_id):
    manifest_bytes = manifest_path.read_bytes()
    case = workloads(manifest_path)[case_id]
    contract = output_contract(case["family"], case)
    ref_data = reference_path.read_bytes()
    got_data = candidate_path.read_bytes()
    if not all(zipfile.is_zipfile(BytesIO(raw)) for raw in (ref_data, got_data)):
        raise ValueError("reference and candidate must be NPZ archives")
    with (
            np.load(BytesIO(ref_data), allow_pickle=False) as reference,
            np.load(BytesIO(got_data), allow_pickle=False) as candidate,
    ):
        result = verify(contract, reference, candidate, exact=case["family"] == "row_gather")
    return dict(
        case=case_id,
        schema_version=1,
        nrmse_limit=NRMSE_LIMIT,
        manifest_sha256=sha256(manifest_bytes).hexdigest(),
        reference_sha256=sha256(ref_data).hexdigest(),
        candidate_sha256=sha256(got_data).hexdigest(),
        **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=WORKLOADS)
    args = parser.parse_args()
    try:
        result = audit(args.candidate, args.reference, args.manifest, args.case)
    except (OSError, EOFError, KeyError, TypeError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)

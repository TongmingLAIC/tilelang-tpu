"""Plot the paired BF16 GEMM K-tile experiment from a JSON report."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_bytes())
    pairs = {row["case"]: row for row in report["paired_gemm"]}
    if not pairs:
        parser.error("the report has no valid paired measurements")
    scoped = {s: sorted((row for row in report["rows"] if row["case"] in pairs and row["schedule"] == s),
                        key=lambda row: row["shape"]["M"]) for s in ("default", "wide_k")}
    rows = scoped["default"]
    m = [row["shape"]["M"] for row in rows]
    f, (latency, ratio) = plt.subplots(1, 2, figsize=(8.4, 3.35), layout="constrained")
    for key, label, color, marker in (("default", "K tile 128", "#176589", "o"),
                                      ("wide_k", "K tile 256", "#ad5b19", "s")):
        records = scoped[key]
        values = [pairs[row["case"]]["matched_median_us"][key] / 1000 for row in records]
        latency.plot(m, values, marker=marker, label=label, color=color, linewidth=1.6, markersize=5)
    paired = [pairs[row["case"]] for row in rows]
    for x, row in zip(m, paired, strict=True):
        points = [sum(values) / len(values) for values in row["seed_speedups"].values()]
        ratio.scatter([x] * len(points), points, s=15, color="#47746e", alpha=0.65, zorder=3)
    ratio.plot(m, [row["speedup"] for row in paired], "D-", color="#2b534d", markersize=4, linewidth=1.35)
    ratio.axhline(1.0, color="0.45", linewidth=0.9, linestyle=":")
    latency.set_ylabel("Resident launch + sync (ms)")
    ratio.set_ylabel("Paired speedup (K128 / K256)")
    latency.legend(frameon=False, loc="upper left")
    for axis in (latency, ratio):
        axis.set_xscale("log", base=2)
        axis.xaxis.set_major_locator(FixedLocator(m))
        axis.xaxis.set_major_formatter(ScalarFormatter())
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set_xlabel("Output rows M")
        axis.grid(axis="y", color="0.88", linewidth=0.65)
        axis.spines[["top", "right"]].set_visible(False)
    f.suptitle("BM1690E  |  BF16 GEMM, N = K = 4,096", ha="left", x=0.025, fontsize=12)
    f.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()

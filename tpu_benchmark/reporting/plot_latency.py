"""Plot each operator's verified BM1690E timing results in milliseconds."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

from . import FAMILY_NAMES


SCOPES = {"resident": "Resident launch and sync", "complete": "Full host call"}


def draw_scope(axis, rows, scope):
    labels = [f"{row['case']} [K256]" if row["schedule"] == "wide_k" else row["case"] for row in rows]
    axis.set_title(SCOPES[scope], loc="left", fontsize=11, fontweight="medium")
    axis.set_yticks(range(len(rows)), labels, fontfamily="monospace", fontsize=8)
    axis.set_ylim(len(rows) - 0.4, -0.6)
    axis.tick_params(axis="y", length=0, pad=8)
    axis.spines[["top", "left", "right"]].set_visible(False)
    axis.spines["bottom"].set_color("#b6c1c8")
    axis.grid(axis="x", color="#e4ebef", linewidth=0.85)
    axis.set_axisbelow(True)
    axis.text(1.02, 1.018, "P50 (ms)", transform=axis.transAxes, fontsize=8, color="#26343c")

    all_times = []
    for y, row in enumerate(rows):
        if "median_us" not in row:
            axis.text(1.02, y, "No timing", transform=axis.get_yaxis_transform(), va="center",
                      color="#6b7277", fontsize=8)
            continue
        low, middle, high = (row[key] / 1000 for key in ("p10_us", "median_us", "p90_us"))
        all_times.extend((low, middle, high))
        color = "#a14d18" if row["schedule"] == "wide_k" else "#16658a"
        axis.hlines(y, low, high, color=color, alpha=0.64, linewidth=1.8)
        axis.scatter(middle, y, s=24, color=color, zorder=3)
        axis.text(1.02, y, f"{middle:,.3f}", transform=axis.get_yaxis_transform(), va="center",
                  fontsize=8, color="#26343c")

    scale = ""
    if all_times:
        smallest, largest = min(all_times), max(all_times)
        if largest / smallest >= 8:
            axis.set_xscale("log")
            axis.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            axis.set_xlim(smallest / 1.18, largest * 1.18)
            scale = ", log scale"
        else:
            axis.set_xlim(0, largest * 1.08)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_xlabel(f"Latency (ms{scale})", fontsize=9)


def draw_family(family, rows, output):
    scopes = [(scope, [row for row in rows if row["scope"] == scope]) for scope in SCOPES]
    scopes = [(scope, group) for scope, group in scopes if group]
    weights = [len(group) + 2.4 for _, group in scopes]
    figure, axes = plt.subplots(len(scopes), 1, squeeze=False, figsize=(10.1, 1.0 + 0.28 * sum(weights)),
                               layout="constrained", gridspec_kw={"height_ratios": weights})
    figure.suptitle(f"BM1690E  |  {FAMILY_NAMES[family]}", x=0.015, ha="left", fontsize=15)
    figure.text(0.985, 0.986, "P50 markers  ·  P10–P90 intervals", ha="right", va="top",
                fontsize=9, color="#435663")
    for axis, (scope, group) in zip(axes[:, 0], scopes, strict=True):
        draw_scope(axis, group, scope)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_bytes())
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for family in FAMILY_NAMES:
        rows = [row for row in report["rows"] if row["family"] == family]
        if any("median_us" in row for row in rows):
            draw_family(family, rows, args.output_directory / f"{family}.png")


if __name__ == "__main__":
    main()

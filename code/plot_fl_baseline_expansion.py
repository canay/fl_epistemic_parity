"""Render figures for the SCI-f03 FL baseline expansion."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
COL = {
    "central": "#666666",
    "fedavg": "#0072B2",
    "fedprox": "#D55E00",
    "scaffold": "#009E73",
}
METHOD_LABEL = {"central": "Central", "fedavg": "FedAvg", "fedprox": "FedProx", "scaffold": "SCAFFOLD"}


plt.rcParams.update(
    {
        # Open Sans is the available project fallback when Liberation Sans is absent.
        "font.family": "Open Sans",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)


def rows(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fval(row: Dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        return float("nan")
    return float(value)


def save(fig: plt.Figure, fig_dir: Path, name: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def label_partition(row: Dict[str, str]) -> str:
    part = row["partition"]
    if part == "pooled":
        return "pooled"
    if part == "iid":
        base = "IID"
    else:
        base = r"$\alpha$=" + part.replace("a", "")
    if float(row["participation"]) < 1.0:
        return f"{base}\n50% clients"
    return f"{base}\nfull"


def find_bench(bench: List[Dict[str, str]], method: str, part: str, participation: float) -> Dict[str, str] | None:
    for row in bench:
        if (
            row["method"] == method
            and row["partition"] == part
            and abs(float(row["participation"]) - participation) < 1e-9
        ):
            return row
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--fig-dir", type=Path, default=None)
    args = ap.parse_args()
    run_dir = args.run_dir
    fig_dir = args.fig_dir or (ROOT / "figures" / run_dir.name)

    bench = rows(run_dir / "benchmark_results.csv")
    cond = rows(run_dir / "condition_summary.csv")

    main_parts = ["iid", "a1", "a0.1", "a0.05"]
    methods = ["fedavg", "fedprox", "scaffold"]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True)
    x = np.arange(len(main_parts))
    width = 0.23
    for mi, method in enumerate(methods):
        vals_acc, vals_ece = [], []
        xs = []
        for part in main_parts:
            row = find_bench(bench, method, part, 1.0)
            if row is None:
                continue
            xs.append(main_parts.index(part))
            vals_acc.append(fval(row, "acc_mean"))
            vals_ece.append(100 * fval(row, "ece_mean"))
        if not vals_acc:
            continue
        offset = (mi - 1) * width
        axes[0].bar(np.array(xs) + offset, vals_acc, width=width, color=COL[method], label=METHOD_LABEL[method])
        axes[1].bar(np.array(xs) + offset, vals_ece, width=width, color=COL[method])
    axes[0].set_ylabel("mean accuracy")
    axes[1].set_ylabel("mean ECE (%)")
    for ax in axes:
        ax.set_xticks(x, ["IID", r"$\alpha$=1", r"$\alpha$=0.1", r"$\alpha$=0.05"])
        ax.set_xlabel("label-distribution skew")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        ncol=3,
    )
    fig.subplots_adjust(top=0.84)
    save(fig, fig_dir, "fig_fl_algorithm_accuracy_ece")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True)
    for mi, method in enumerate(methods):
        vals_top5, vals_cos = [], []
        xs = []
        for part in main_parts:
            row = find_bench(bench, method, part, 1.0)
            if row is None:
                continue
            xs.append(main_parts.index(part))
            vals_top5.append(fval(row, "vscent_top5_mean"))
            vals_cos.append(fval(row, "vscent_cosine_mean"))
        if not vals_top5:
            continue
        axes[0].plot(xs, vals_top5, marker="o", lw=1.4, color=COL[method], label=METHOD_LABEL[method])
        axes[1].plot(xs, vals_cos, marker="o", lw=1.4, color=COL[method])
    axes[0].set_ylabel("top-5 agreement vs central")
    axes[1].set_ylabel("cosine agreement vs central")
    for ax in axes:
        ax.set_xticks(x, ["IID", r"$\alpha$=1", r"$\alpha$=0.1", r"$\alpha$=0.05"])
        ax.set_xlabel("label-distribution skew")
        ax.set_ylim(0, 1.02)
    axes[0].legend(frameon=False)
    save(fig, fig_dir, "fig_fl_algorithm_explanation_agreement")

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for method in methods:
        xs, ys, labels = [], [], []
        for row in bench:
            if row["method"] != method or row["partition"] == "pooled":
                continue
            xs.append(fval(row, "train_seconds_mean"))
            ys.append(fval(row, "acc_mean") - 100 * fval(row, "ece_mean") / 1000.0)
            labels.append(label_partition(row))
        ax.scatter(xs, ys, s=38, color=COL[method], label=METHOD_LABEL[method], alpha=0.88)
    ax.set_xlabel("mean training time per unit (s)")
    ax.set_ylabel("accuracy minus ECE/10")
    ax.legend(frameon=False)
    save(fig, fig_dir, "fig_fl_runtime_tradeoff")

    severe = [r for r in cond if r["partition"] in ("a0.1", "a0.05") and r["method"] in ("fedavg", "fedprox")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=False)
    for ax, metric, ylabel in [
        (axes[0], "acc_mean", "mean accuracy"),
        (axes[1], "local_dis_mean", "client/global disagreement"),
    ]:
        groups = []
        vals = []
        colors = []
        for method in ["fedavg", "fedprox"]:
            for part in ["a0.1", "a0.05"]:
                for pp in [1.0, 0.5]:
                    subset = [
                        r
                        for r in severe
                        if r["method"] == method and r["partition"] == part and abs(float(r["participation"]) - pp) < 1e-9
                    ]
                    if not subset:
                        continue
                    groups.append(f"{METHOD_LABEL[method]}\n{part.replace('a', 'a=')}\n{'full' if pp == 1.0 else '50%'}")
                    vals.append(float(np.nanmean([fval(r, metric) for r in subset])))
                    colors.append(COL[method])
        ax.bar(np.arange(len(vals)), vals, color=colors)
        ax.set_xticks(np.arange(len(vals)), groups, rotation=45, ha="right")
        ax.set_ylabel(ylabel)
    save(fig, fig_dir, "fig_partial_participation")

    print(f"saved figures to {fig_dir}")


if __name__ == "__main__":
    main()

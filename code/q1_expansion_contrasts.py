"""Paired non-accuracy contrasts for the comparator expansion."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
from q1_extra_analysis import bootstrap_ci, rank_biserial_from_diff
from run_fl_baseline_expansion import attr_agreement, group_attr, load_dataset

EXP = ROOT / "results" / "fl_baseline_expansion_vps_20260614_125648"
OUT = ROOT / "results" / "q1_extra" / "expansion_nonaccuracy_contrasts.csv"
DATA = ROOT / "data"
DATASETS = ["adult", "bank_marketing", "credit_g"]
SEEDS = range(5)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def raw(ds: str, cond: str, seed: int) -> np.lib.npyio.NpzFile:
    return np.load(EXP / "raw" / f"{ds}__{cond}__s{seed}.npz")


def metric_value(ds: str, cond: str, seed: int, metric: str, data_cache: Dict[str, Dict[str, object]], local_rows: List[Dict[str, str]]) -> float:
    d = raw(ds, cond, seed)
    if metric == "vscent_top5":
        cent = raw(ds, "central", seed)
        groups = data_cache[ds]["groups"]
        return attr_agreement(
            group_attr(d["ig"].astype(float), groups),
            group_attr(cent["ig"].astype(float), groups),
        )["top5"]
    if metric == "local_dis":
        row = next(r for r in local_rows if r["dataset"] == ds and r["condition"] == cond and int(r["seed"]) == seed)
        return float(row["dis_mean"])
    if metric == "local_expl_cos":
        row = next(r for r in local_rows if r["dataset"] == ds and r["condition"] == cond and int(r["seed"]) == seed)
        return float(row["expl_cos_mean"])
    raise ValueError(metric)


def main() -> None:
    data_cache = {ds: load_dataset(DATA, ds) for ds in DATASETS}
    local_rows = read_csv(EXP / "local_global.csv")
    contrasts: List[Tuple[str, str]] = [
        ("fedprox_a0.1_full_E5", "fedavg_a0.1_full_E5"),
        ("scaffold_a0.1_full_E5", "fedavg_a0.1_full_E5"),
        ("fedprox_a0.05_full_E5", "fedavg_a0.05_full_E5"),
        ("scaffold_a0.05_full_E5", "fedavg_a0.05_full_E5"),
        ("fedlc_a0.1_full_E5", "fedavg_a0.1_full_E5"),
        ("fedlc_a0.05_full_E5", "fedavg_a0.05_full_E5"),
        ("fedcal_a0.1_full_E5", "fedavg_a0.1_full_E5"),
        ("fedcal_a0.05_full_E5", "fedavg_a0.05_full_E5"),
        ("fedavg_a0.1_pp50_E5", "fedavg_a0.1_full_E5"),
        ("fedavg_a0.05_pp50_E5", "fedavg_a0.05_full_E5"),
    ]
    rows: List[Dict[str, object]] = []
    for cond, base in contrasts:
        for metric in ["vscent_top5", "local_dis", "local_expl_cos"]:
            x, y = [], []
            for ds in DATASETS:
                for seed in SEEDS:
                    x.append(metric_value(ds, cond, seed, metric, data_cache, local_rows))
                    y.append(metric_value(ds, base, seed, metric, data_cache, local_rows))
            xa = np.array(x, dtype=float)
            ya = np.array(y, dtype=float)
            diff = xa - ya
            try:
                p = float(stats.wilcoxon(xa, ya).pvalue)
            except ValueError:
                p = float("nan")
            lo, hi = bootstrap_ci(diff)
            rows.append({
                "condition": cond,
                "baseline": base,
                "metric": metric,
                "n_blocks": len(diff),
                "condition_mean": float(xa.mean()),
                "baseline_mean": float(ya.mean()),
                "mean_diff_condition_minus_baseline": float(diff.mean()),
                "ci95_low": lo,
                "ci95_high": hi,
                "rank_biserial": rank_biserial_from_diff(diff),
                "wilcoxon_p": p,
            })
    write_csv(OUT, rows)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

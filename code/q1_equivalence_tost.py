"""Q1 audit add-on: TOST practical-equivalence tests for the parity claims.

The manuscript labels some federated conditions as practically close to the
centralized reference on accuracy and AUC. A null Wilcoxon result alone is not
evidence of equivalence. This script adds a two one-sided test (TOST) against a
descriptive smallest-effect-size-of-interest (SESOI) margin and the matched 90%
bootstrap confidence interval (a 90% CI fully inside the margin is the
CI-inclusion form of a TOST at alpha = 0.05). The margin is descriptive, not
pre-registered.

Reads the saved primary-grid run outputs and writes:
  results/q1_extra/tost_equivalence.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
import fedlab as F

RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "q1_extra" / "tost_equivalence.csv"

# Descriptive practical-equivalence margins on the audited scale (not pre-registered).
MARGIN = {"acc": 0.01, "auc": 0.01}  # 1.0 percentage point
# Conditions whose closeness to centralized is asserted in the text.
CONDITIONS = ["fed_iid_E1", "fed_a10_E1", "fed_iid_E5", "fed_a10_E5"]
METRICS = ["acc", "auc"]


def unit_metric(ds: str, cond: str, seed: int, y: np.ndarray, metric: str) -> float:
    P = np.load(RAW / f"{ds}__{cond}__s{seed}.npz")["test_proba"].astype(float)
    if metric == "acc":
        return float((P.argmax(axis=1) == y).mean())
    return float(roc_auc_score(y, P[:, 1]))


def bootstrap_ci(diff: np.ndarray, level: float, n_boot: int = 10000, seed: int = 20260623) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo = (1.0 - level) / 2.0
    return float(np.quantile(means, lo)), float(np.quantile(means, 1.0 - lo))


def tost_paired_t(diff: np.ndarray, margin: float) -> Tuple[float, float, float]:
    n = len(diff)
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(n))
    if se == 0.0:
        # Degenerate: all paired differences identical. Equivalent iff |mean| < margin.
        p = 0.0 if abs(mean) < margin else 1.0
        return p, p, p
    df = n - 1
    t_lower = (mean - (-margin)) / se   # H0: mean <= -margin
    p_lower = float(stats.t.sf(t_lower, df))
    t_upper = (mean - margin) / se      # H0: mean >= +margin
    p_upper = float(stats.t.cdf(t_upper, df))
    return p_lower, p_upper, max(p_lower, p_upper)


def main() -> None:
    datasets = {ds: F.load_dataset(ds)["y_test"] for ds in F.DATASETS}
    rows: List[Dict[str, object]] = []
    for cond in CONDITIONS:
        for metric in METRICS:
            margin = MARGIN[metric]
            cen, con = [], []
            for ds in F.DATASETS:
                y = datasets[ds]
                for seed in range(F.N_SEEDS):
                    cen.append(unit_metric(ds, "central", seed, y, metric))
                    con.append(unit_metric(ds, cond, seed, y, metric))
            diff = np.array(con) - np.array(cen)
            p_lower, p_upper, p_tost = tost_paired_t(diff, margin)
            lo90, hi90 = bootstrap_ci(diff, 0.90)
            within = bool(lo90 > -margin and hi90 < margin)
            rows.append({
                "condition": cond,
                "metric": metric,
                "n_blocks": len(diff),
                "margin": margin,
                "mean_diff": float(diff.mean()),
                "ci90_low": lo90,
                "ci90_high": hi90,
                "ci90_within_margin": within,
                "tost_p_lower": p_lower,
                "tost_p_upper": p_upper,
                "tost_p": p_tost,
                "equivalent_at_0.05": bool(p_tost < 0.05),
            })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}")
    for r in rows:
        print(f"  {r['condition']:12s} {r['metric']}: diff={r['mean_diff']*100:+.2f}pp "
              f"CI90=[{r['ci90_low']*100:+.2f},{r['ci90_high']*100:+.2f}]pp "
              f"within±{r['margin']*100:.0f}pp={r['ci90_within_margin']} "
              f"TOST p={r['tost_p']:.4f} equiv={r['equivalent_at_0.05']}")


if __name__ == "__main__":
    main()

"""Q1 audit add-on: selection-round sensitivity for client/global disagreement.

A reviewer concern is that the server selects the reporting round r* by global
validation accuracy, which could inflate client/global disagreement. This script
(1) summarizes the selected-round r* distribution per comparator method, and
(2) re-trains the severe-skew FedAvg conditions and recomputes client/global
prediction disagreement at BOTH the selected round r* and the final round R=40.
If the two are similar, the metric is not an artifact of server-side selection.

The re-training mirrors run_fl_baseline_expansion.train_federated for the FedAvg
path and reuses the identical per-unit seeding, so the selected-round value
reproduces the main local_global.csv (a built-in consistency check).

Writes:
  results/q1_extra/round_star_summary.csv
  results/q1_extra/client_global_round_sensitivity.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
import run_fl_baseline_expansion as R

EXP = ROOT / "results" / "fl_baseline_expansion_vps_20260614_125648"
OUT = ROOT / "results" / "q1_extra"
DATASETS = ["adult", "bank_marketing", "credit_g"]
SEEDS = range(5)
ROUNDS = 40
LOCAL_E = 5


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def round_star_summary() -> None:
    rows = read_csv(EXP / "performance.csv")
    by_method: Dict[str, List[int]] = {}
    for r in rows:
        if r["method"] == "central":
            continue
        by_method.setdefault(r["method"], []).append(int(r["best_round"]))
    out = []
    for method, vals in sorted(by_method.items()):
        a = np.array(vals, dtype=float)
        out.append({
            "method": method,
            "n_units": len(a),
            "best_round_mean": float(a.mean()),
            "best_round_median": float(np.median(a)),
            "best_round_min": int(a.min()),
            "best_round_max": int(a.max()),
            "frac_at_final_round": float((a >= ROUNDS).mean()),
        })
    write_csv(OUT / "round_star_summary.csv", out)
    print("round_star_summary.csv:")
    for o in out:
        print(f"  {o['method']:8s} r* mean={o['best_round_mean']:.1f} median={o['best_round_median']:.0f} "
              f"range=[{o['best_round_min']},{o['best_round_max']}] frac_final={o['frac_at_final_round']:.2f}")


def client_global_dis(clients: List[List[np.ndarray]], glob_pred: np.ndarray, Xte: np.ndarray) -> float:
    cm = R.MLP(Xte.shape[1])
    vals = []
    for cp in clients:
        cm.set_params(cp)
        vals.append(float((cm.predict(Xte) != glob_pred).mean()))
    return float(np.mean(vals))


def fedavg_two_rounds(Xtr, ytr, parts, Xval, yval, bs, rng, Xte):
    """FedAvg mirroring train_federated; returns client/global disagreement at
    the selected round r* and at the final round R."""
    d = Xtr.shape[1]
    glob = R.MLP(d, rng=rng)
    sizes = np.array([len(p) for p in parts], dtype=float)
    w = sizes / sizes.sum()
    best_acc, best_round = -1.0, 0
    best_clients: List[List[np.ndarray]] = []
    best_glob = glob.get_params()
    for r in range(1, ROUNDS + 1):
        gp = glob.get_params()
        local_params = []
        for p in parts:
            client = R.MLP(d)
            client.set_params(gp)
            client.sgd_epochs(Xtr[p], ytr[p], R.LR, bs, rng, LOCAL_E)
            local_params.append(client.get_params())
        glob.set_params(R.weighted_average(local_params, w))
        acc = float((glob.predict(Xval) == yval).mean())
        if acc > best_acc:
            best_acc, best_round = acc, r
            best_clients = [R.copy_params(cp) for cp in local_params]
            best_glob = glob.get_params()
        if r == ROUNDS:
            final_clients = [R.copy_params(cp) for cp in local_params]
            final_glob = glob.get_params()
    gm = R.MLP(d)
    gm.set_params(best_glob)
    dis_star = client_global_dis(best_clients, gm.predict(Xte), Xte)
    gm.set_params(final_glob)
    dis_final = client_global_dis(final_clients, gm.predict(Xte), Xte)
    return best_round, dis_star, dis_final


def sensitivity() -> None:
    rows: List[Dict[str, object]] = []
    for label, alpha in [("a0.1", 0.1), ("a0.05", 0.05)]:
        for ds in DATASETS:
            data = R.load_dataset(R.DEFAULT_DATA_DIR, ds)
            Xtr_full, ytr_full = data["X_train"], data["y_train"]
            Xte = data["X_test"]
            rng_val = np.random.default_rng(12345)
            perm = rng_val.permutation(len(ytr_full))
            n_val = int(R.VAL_FRAC * len(ytr_full))
            Xval, yval = Xtr_full[perm[:n_val]], ytr_full[perm[:n_val]]
            Xtr, ytr = Xtr_full[perm[n_val:]], ytr_full[perm[n_val:]]
            for seed in SEEDS:
                rng = np.random.default_rng(1000 * seed + R.DS_OFF[ds])
                parts, _ = R.partition_dirichlet(ytr, R.K_CLIENTS, alpha, rng, R.MIN_PER_CLIENT[ds])
                br, dis_star, dis_final = fedavg_two_rounds(Xtr, ytr, parts, Xval, yval, R.BATCH[ds], rng, Xte)
                rows.append({
                    "dataset": ds, "alpha": alpha, "seed": seed,
                    "best_round": br,
                    "dis_selected_round": dis_star,
                    "dis_final_round": dis_final,
                    "abs_diff": abs(dis_star - dis_final),
                })
    write_csv(OUT / "client_global_round_sensitivity.csv", rows)
    # pooled summary per alpha
    print("client_global_round_sensitivity.csv (pooled per alpha):")
    for label, alpha in [("a0.1", 0.1), ("a0.05", 0.05)]:
        sub = [r for r in rows if r["alpha"] == alpha]
        ds_ = np.array([r["dis_selected_round"] for r in sub])
        df_ = np.array([r["dis_final_round"] for r in sub])
        print(f"  alpha={alpha}: selected r* dis={ds_.mean()*100:.1f}% final-round dis={df_.mean()*100:.1f}% "
              f"mean|diff|={np.mean(np.abs(ds_-df_))*100:.1f}pp")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    round_star_summary()
    sensitivity()


if __name__ == "__main__":
    main()

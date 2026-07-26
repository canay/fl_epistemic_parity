"""Q1 audit add-on diagnostics for SCI-f03.

This script reads the already saved raw run outputs and writes additional
robustness tables requested by the Q1 audit:

  results/q1_extra/performance_extra.csv
  results/q1_extra/condition_robustness.csv
  results/q1_extra/primary_contrasts.csv
  results/q1_extra/stats_tests_adjusted.csv
  results/q1_extra/partition_composition.csv
  results/q1_extra/partition_summary.csv
  results/q1_extra/bank_class_sensitive.csv
  results/q1_extra/temperature_control.csv  (optional retraining)
  results/q1_extra/q1_extra_tables.tex
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy import optimize, stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
import fedlab as F

RAW = ROOT / "results" / "raw"
RES = ROOT / "results"
OUT = RES / "q1_extra"

DS_OFF = {"adult": 1, "bank_marketing": 2, "credit_g": 3}


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def logits_from_proba(P: np.ndarray) -> np.ndarray:
    eps = 1e-12
    return np.log(np.clip(P, eps, 1.0))


def fixed_ece(conf: np.ndarray, correct: np.ndarray, bins: int = F.ECE_BINS) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    out = 0.0
    n = len(conf)
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            out += m.sum() / n * abs(float(conf[m].mean()) - float(correct[m].mean()))
    return float(out)


def adaptive_ece(conf: np.ndarray, correct: np.ndarray, bins: int = F.ECE_BINS) -> float:
    n = len(conf)
    order = np.argsort(conf)
    parts = np.array_split(order, min(bins, n))
    out = 0.0
    for idx in parts:
        if len(idx) == 0:
            continue
        out += len(idx) / n * abs(float(conf[idx].mean()) - float(correct[idx].mean()))
    return float(out)


def classwise_ece(P: np.ndarray, y: np.ndarray, bins: int = F.ECE_BINS) -> float:
    vals = []
    for c in range(P.shape[1]):
        conf = P[:, c]
        correct = (y == c).astype(float)
        vals.append(fixed_ece(conf, correct, bins))
    return float(np.mean(vals))


def mce(conf: np.ndarray, correct: np.ndarray, bins: int = F.ECE_BINS) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    vals = []
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            vals.append(abs(float(conf[m].mean()) - float(correct[m].mean())))
    return float(max(vals, default=0.0))


def metric_row(dataset: str, condition: str, seed: int, y: np.ndarray, P: np.ndarray) -> Dict[str, object]:
    pred = P.argmax(axis=1)
    conf = P.max(axis=1)
    correct = (pred == y).astype(float)
    pos_rate = float(y.mean())
    majority_label = int(pos_rate >= 0.5)
    majority_acc = max(pos_rate, 1.0 - pos_rate)
    eps = 1e-12
    nll = -float(np.mean(np.log(np.clip(P[np.arange(len(y)), y], eps, 1.0))))
    return {
        "dataset": dataset,
        "condition": condition,
        "seed": seed,
        "acc": float(correct.mean()),
        "auc": float(roc_auc_score(y, P[:, 1])),
        "pr_auc": float(average_precision_score(y, P[:, 1])),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "recall_pos": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "recall_neg": float(recall_score(y, pred, pos_label=0, zero_division=0)),
        "pred_pos_rate": float((pred == 1).mean()),
        "test_pos_rate": pos_rate,
        "majority_label": majority_label,
        "majority_acc": float(majority_acc),
        "acc_minus_majority": float(correct.mean() - majority_acc),
        "ece15": fixed_ece(conf, correct),
        "adaptive_ece15": adaptive_ece(conf, correct),
        "classwise_ece15": classwise_ece(P, y),
        "mce15": mce(conf, correct),
        "brier": float(np.mean((P[:, 1] - y) ** 2)),
        "nll": nll,
        "mean_conf": float(conf.mean()),
        "overconf": float(conf.mean() - correct.mean()),
    }


def mean_std(vals: Iterable[float]) -> Tuple[float, float]:
    a = np.array(list(vals), dtype=float)
    return float(a.mean()), float(a.std())


def bootstrap_ci(diff: np.ndarray, n_boot: int = 10000, seed: int = 20260622) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def rank_biserial_from_diff(diff: np.ndarray) -> float:
    nz = diff[np.abs(diff) > 1e-15]
    if len(nz) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nz))
    w_pos = float(ranks[nz > 0].sum())
    w_neg = float(ranks[nz < 0].sum())
    denom = len(nz) * (len(nz) + 1) / 2.0
    return float((w_pos - w_neg) / denom)


def holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return [float(x) for x in adj]


def benjamini_hochberg(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)[::-1]
    adj = np.empty(m, dtype=float)
    running = 1.0
    for rank_from_end, i in enumerate(order):
        rank = m - rank_from_end
        running = min(running, pvals[i] * m / rank)
        adj[i] = min(1.0, running)
    return [float(x) for x in adj]


def add_adjusted_pvalues() -> None:
    rows = read_csv(RES / "stats_tests.csv")
    groups: Dict[Tuple[str, str], List[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["test"], r["metric"]), []).append(i)
    for _, idxs in groups.items():
        pvals = [float(rows[i]["p"]) for i in idxs]
        h = holm(pvals)
        b = benjamini_hochberg(pvals)
        for i, hv, bv in zip(idxs, h, b):
            rows[i]["p_holm_family_test_metric"] = hv
            rows[i]["p_bh_family_test_metric"] = bv
    write_csv(OUT / "stats_tests_adjusted.csv", rows)  # type: ignore[arg-type]


def load_primary_units() -> Tuple[Dict[str, Dict[str, object]], List[Dict[str, object]]]:
    datasets = {ds: F.load_dataset(ds) for ds in F.DATASETS}
    rows = []
    for ds in F.DATASETS:
        y = datasets[ds]["y_test"]
        for cond, _, _ in F.condition_list():
            for seed in range(F.N_SEEDS):
                path = RAW / f"{ds}__{cond}__s{seed}.npz"
                d = np.load(path)
                rows.append(metric_row(ds, cond, seed, y, d["test_proba"].astype(float)))
    return datasets, rows


def summarize_conditions(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    metrics = [
        "acc",
        "auc",
        "pr_auc",
        "balanced_acc",
        "mcc",
        "recall_pos",
        "pred_pos_rate",
        "ece15",
        "adaptive_ece15",
        "classwise_ece15",
        "mce15",
        "brier",
        "nll",
        "overconf",
    ]
    out = []
    for ds in F.DATASETS:
        for cond, _, _ in F.condition_list():
            subset = [r for r in rows if r["dataset"] == ds and r["condition"] == cond]
            row: Dict[str, object] = {"dataset": ds, "condition": cond, "n": len(subset)}
            for metric in metrics:
                m, s = mean_std(float(r[metric]) for r in subset)
                row[f"{metric}_mean"] = m
                row[f"{metric}_std"] = s
            row["majority_acc"] = subset[0]["majority_acc"]
            row["test_pos_rate"] = subset[0]["test_pos_rate"]
            out.append(row)
    return out


def primary_contrasts(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    metrics = ["acc", "auc", "pr_auc", "balanced_acc", "mcc", "ece15", "adaptive_ece15", "classwise_ece15", "brier", "nll", "overconf"]
    out = []
    for cond, _, _ in F.condition_list():
        if cond == "central":
            continue
        for metric in metrics:
            central = []
            test = []
            for ds in F.DATASETS:
                for seed in range(F.N_SEEDS):
                    c = [r for r in rows if r["dataset"] == ds and r["condition"] == "central" and int(r["seed"]) == seed][0]
                    t = [r for r in rows if r["dataset"] == ds and r["condition"] == cond and int(r["seed"]) == seed][0]
                    central.append(float(c[metric]))
                    test.append(float(t[metric]))
            central_a = np.array(central)
            test_a = np.array(test)
            diff = test_a - central_a
            try:
                w = stats.wilcoxon(test_a, central_a)
                p = float(w.pvalue)
            except ValueError:
                p = float("nan")
            lo, hi = bootstrap_ci(diff)
            out.append({
                "condition": cond,
                "metric": metric,
                "n_blocks": len(diff),
                "central_mean": float(central_a.mean()),
                "condition_mean": float(test_a.mean()),
                "mean_diff_condition_minus_central": float(diff.mean()),
                "ci95_low": lo,
                "ci95_high": hi,
                "rank_biserial": rank_biserial_from_diff(diff),
                "wilcoxon_p": p,
            })
    for metric in metrics:
        idxs = [i for i, r in enumerate(out) if r["metric"] == metric]
        pvals = [float(out[i]["wilcoxon_p"]) for i in idxs]
        pvals = [1.0 if math.isnan(p) else p for p in pvals]
        h = holm(pvals)
        b = benjamini_hochberg(pvals)
        for i, hv, bv in zip(idxs, h, b):
            out[i]["p_holm_by_metric"] = hv
            out[i]["p_bh_by_metric"] = bv
    return out


def partition_dirichlet_with_repair(y: np.ndarray, k: int, alpha: float, rng: np.random.Generator, min_size: int) -> Tuple[List[np.ndarray], bool]:
    classes = np.unique(y)
    parts: List[List[int]] = [[] for _ in range(k)]
    for _ in range(50000):
        parts = [[] for _ in range(k)]
        for c in classes:
            idx_c = rng.permutation(np.where(y == c)[0])
            p = rng.dirichlet(alpha * np.ones(k))
            cuts = (np.cumsum(p)[:-1] * len(idx_c)).astype(int)
            for j, chunk in enumerate(np.split(idx_c, cuts)):
                parts[j].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.array(p, dtype=np.int64)) for p in parts], False
    for j in range(k):
        while len(parts[j]) < min_size:
            big = max(range(k), key=lambda q: len(parts[q]))
            parts[j].append(parts[big].pop())
    return [np.sort(np.array(p, dtype=np.int64)) for p in parts], True


def partition_rows(datasets: Dict[str, Dict[str, object]]) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    rows = []
    for ds in F.DATASETS:
        y_full = datasets[ds]["y_train"]
        rng_val = np.random.default_rng(12345)
        perm = rng_val.permutation(len(y_full))
        n_val = int(F.VAL_FRAC * len(y_full))
        ytr = y_full[perm[n_val:]]
        for cond, part, _ in F.condition_list():
            if cond == "central":
                continue
            for seed in range(F.N_SEEDS):
                rng = np.random.default_rng(1000 * seed + DS_OFF[ds])
                if part == "iid":
                    parts = F.partition_iid(ytr, F.K, rng)
                    repaired = False
                else:
                    parts, repaired = partition_dirichlet_with_repair(ytr, F.K, float(part), rng, F.MIN_PER_CLIENT[ds])
                sizes = np.array([len(p) for p in parts], dtype=float)
                pos_rates = np.array([float(ytr[p].mean()) for p in parts], dtype=float)
                weights = sizes / sizes.sum()
                global_pos = float(ytr.mean())
                rows.append({
                    "dataset": ds,
                    "condition": cond,
                    "seed": seed,
                    "partition": part,
                    "client_size_min": int(sizes.min()),
                    "client_size_max": int(sizes.max()),
                    "client_size_cv": float(sizes.std() / sizes.mean()),
                    "positive_rate_min": float(pos_rates.min()),
                    "positive_rate_max": float(pos_rates.max()),
                    "positive_rate_weighted_sd": float(np.sqrt(np.sum(weights * (pos_rates - global_pos) ** 2))),
                    "global_train_positive_rate": global_pos,
                    "deterministic_repair_invoked": repaired,
                })
    summary = []
    for ds in F.DATASETS:
        for cond, part, _ in F.condition_list():
            if cond == "central":
                continue
            sub = [r for r in rows if r["dataset"] == ds and r["condition"] == cond]
            summary.append({
                "dataset": ds,
                "condition": cond,
                "partition": part,
                "size_min_range": f"{min(int(r['client_size_min']) for r in sub)}--{max(int(r['client_size_min']) for r in sub)}",
                "size_max_range": f"{min(int(r['client_size_max']) for r in sub)}--{max(int(r['client_size_max']) for r in sub)}",
                "positive_rate_min_range": f"{min(float(r['positive_rate_min']) for r in sub):.3f}--{max(float(r['positive_rate_min']) for r in sub):.3f}",
                "positive_rate_max_range": f"{min(float(r['positive_rate_max']) for r in sub):.3f}--{max(float(r['positive_rate_max']) for r in sub):.3f}",
                "weighted_pos_rate_sd_mean": float(np.mean([float(r["positive_rate_weighted_sd"]) for r in sub])),
                "repair_count": int(sum(bool(r["deterministic_repair_invoked"]) for r in sub)),
            })
    return rows, summary


def fit_temperature(logits_val: np.ndarray, yval: np.ndarray) -> float:
    def objective(log_t: float) -> float:
        T = float(np.exp(log_t))
        P = softmax(logits_val / T)
        eps = 1e-12
        return -float(np.mean(np.log(np.clip(P[np.arange(len(yval)), yval], eps, 1.0))))

    res = optimize.minimize_scalar(objective, bounds=(math.log(0.05), math.log(20.0)), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(res.x))


def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    return softmax(logits_from_proba(P) / T)


def run_temperature_control() -> List[Dict[str, object]]:
    rows = []
    selected = {"central": (None, None), "fed_iid_E5": ("iid", 5), "fed_a0.1_E5": (0.1, 5)}
    for ds in F.DATASETS:
        data = F.load_dataset(ds)
        Xtr_full, ytr_full = data["X_train"], data["y_train"]
        Xte, yte = data["X_test"], data["y_test"]
        rng_val = np.random.default_rng(12345)
        perm = rng_val.permutation(len(ytr_full))
        n_val = int(F.VAL_FRAC * len(ytr_full))
        val_i, tr_i = perm[:n_val], perm[n_val:]
        Xval, yval = Xtr_full[val_i], ytr_full[val_i]
        Xtr, ytr = Xtr_full[tr_i], ytr_full[tr_i]
        for cond, (part, E) in selected.items():
            for seed in range(F.N_SEEDS):
                rng = np.random.default_rng(1000 * seed + DS_OFF[ds])
                if cond == "central":
                    model, _ = F.train_centralized(Xtr, ytr, Xval, yval, F.BATCH[ds], rng)
                else:
                    if part == "iid":
                        parts = F.partition_iid(ytr, F.K, rng)
                    else:
                        parts = F.partition_dirichlet(ytr, F.K, float(part), rng, F.MIN_PER_CLIENT[ds])
                    model, _, _ = F.train_fedavg(Xtr, ytr, parts, Xval, yval, F.BATCH[ds], rng, local_epochs=int(E))
                val_logits = model.logits(Xval)
                T = fit_temperature(val_logits, yval)
                P_raw = model.proba(Xte)
                P_temp = apply_temperature(P_raw, T)
                raw = metric_row(ds, cond, seed, yte, P_raw)
                temp = metric_row(ds, cond, seed, yte, P_temp)
                rows.append({
                    "dataset": ds,
                    "condition": cond,
                    "seed": seed,
                    "temperature": T,
                    "acc_raw": raw["acc"],
                    "acc_temp": temp["acc"],
                    "ece15_raw": raw["ece15"],
                    "ece15_temp": temp["ece15"],
                    "adaptive_ece15_raw": raw["adaptive_ece15"],
                    "adaptive_ece15_temp": temp["adaptive_ece15"],
                    "brier_raw": raw["brier"],
                    "brier_temp": temp["brier"],
                    "nll_raw": raw["nll"],
                    "nll_temp": temp["nll"],
                    "overconf_raw": raw["overconf"],
                    "overconf_temp": temp["overconf"],
                })
    return rows


def fmt_mean(rows: List[Dict[str, object]], key: str, scale: float = 1.0, dec: int = 2) -> str:
    vals = np.array([float(r[key]) for r in rows], dtype=float) * scale
    return f"${vals.mean():.{dec}f} \\pm {vals.std():.{dec}f}$"


def write_latex_tables(condition_rows: List[Dict[str, object]], temp_rows: List[Dict[str, object]]) -> None:
    lines = []
    lines.append("% Auto-generated by code/q1_extra_analysis.py")
    lines.append("% ---- Q1 Table: calibration robustness, severe FedAvg E=5 ----")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r"Dataset & ECE15 & Adaptive ECE & Classwise ECE & NLL \\")
    lines.append(r"\midrule")
    for ds, label in [("adult", "Adult"), ("bank_marketing", "Bank"), ("credit_g", "Credit-G")]:
        r = [x for x in condition_rows if x["dataset"] == ds and x["condition"] == "fed_a0.1_E5"][0]
        lines.append(
            f"{label} & ${100*float(r['ece15_mean']):.2f} \\pm {100*float(r['ece15_std']):.2f}$"
            f" & ${100*float(r['adaptive_ece15_mean']):.2f} \\pm {100*float(r['adaptive_ece15_std']):.2f}$"
            f" & ${100*float(r['classwise_ece15_mean']):.2f} \\pm {100*float(r['classwise_ece15_std']):.2f}$"
            f" & ${float(r['nll_mean']):.3f} \\pm {float(r['nll_std']):.3f}$ \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append("")
    lines.append("% ---- Q1 Table: Bank class-sensitive severe-skew checks ----")
    lines.append(r"\begin{tabular}{lccccc}")
    lines.append(r"\toprule")
    lines.append(r"Condition & Accuracy & Majority gap & Balanced acc. & PR AUC & Positive recall \\")
    lines.append(r"\midrule")
    for cond, label in [("central", "Centralized"), ("fed_iid_E5", "FedAvg IID, $E{=}5$"), ("fed_a0.1_E5", r"FedAvg $\alpha{=}0.1$, $E{=}5$")]:
        r = [x for x in condition_rows if x["dataset"] == "bank_marketing" and x["condition"] == cond][0]
        lines.append(
            f"{label} & ${float(r['acc_mean']):.3f} \\pm {float(r['acc_std']):.3f}$"
            f" & ${float(r['acc_mean']) - float(r['majority_acc']):.3f}$"
            f" & ${float(r['balanced_acc_mean']):.3f} \\pm {float(r['balanced_acc_std']):.3f}$"
            f" & ${float(r['pr_auc_mean']):.3f} \\pm {float(r['pr_auc_std']):.3f}$"
            f" & ${float(r['recall_pos_mean']):.3f} \\pm {float(r['recall_pos_std']):.3f}$ \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if temp_rows:
        lines.append("")
        lines.append("% ---- Q1 Table: temperature-scaling diagnostic ----")
        lines.append(r"\begin{tabular}{lccc}")
        lines.append(r"\toprule")
        lines.append(r"Condition & Raw ECE & Temp-scaled ECE & Temp-scaled NLL \\")
        lines.append(r"\midrule")
        for cond, label in [("central", "Centralized"), ("fed_iid_E5", "FedAvg IID, $E{=}5$"), ("fed_a0.1_E5", r"FedAvg $\alpha{=}0.1$, $E{=}5$")]:
            sub = [r for r in temp_rows if r["condition"] == cond]
            lines.append(f"{label} & {fmt_mean(sub, 'ece15_raw', 100)} & {fmt_mean(sub, 'ece15_temp', 100)} & {fmt_mean(sub, 'nll_temp', 1, 3)} \\\\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
    (OUT / "q1_extra_tables.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--temperature-control", action="store_true", help="Retrain selected models and fit validation temperature scaling.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    datasets, perf_rows = load_primary_units()
    cond_rows = summarize_conditions(perf_rows)
    contrasts = primary_contrasts(perf_rows)
    partition_detail, partition_summary = partition_rows(datasets)
    write_csv(OUT / "performance_extra.csv", perf_rows)
    write_csv(OUT / "condition_robustness.csv", cond_rows)
    write_csv(OUT / "primary_contrasts.csv", contrasts)
    write_csv(OUT / "partition_composition.csv", partition_detail)
    write_csv(OUT / "partition_summary.csv", partition_summary)
    write_csv(OUT / "bank_class_sensitive.csv", [r for r in cond_rows if r["dataset"] == "bank_marketing"])
    add_adjusted_pvalues()
    temp_rows: List[Dict[str, object]] = []
    if args.temperature_control:
        temp_rows = run_temperature_control()
        write_csv(OUT / "temperature_control.csv", temp_rows)
    write_latex_tables(cond_rows, temp_rows)
    print(f"wrote Q1 extra diagnostics to {OUT}")


if __name__ == "__main__":
    main()

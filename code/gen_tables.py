"""Emit LaTeX table bodies from results CSVs (pasted verbatim into the .tex)."""
import csv
import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
import fedlab as F

RES = str(ROOT / "results")
DS = F.DATASETS
CONDS = [("central", "Centralized"),
         ("fed_iid_E1", "FedAvg IID, $E{=}1$"),
         ("fed_a10_E1", "FedAvg $\\alpha{=}10$, $E{=}1$"),
         ("fed_a1_E1", "FedAvg $\\alpha{=}1$, $E{=}1$"),
         ("fed_a0.5_E1", "FedAvg $\\alpha{=}0.5$, $E{=}1$"),
         ("fed_a0.1_E1", "FedAvg $\\alpha{=}0.1$, $E{=}1$"),
         ("fed_iid_E5", "FedAvg IID, $E{=}5$"),
         ("fed_a10_E5", "FedAvg $\\alpha{=}10$, $E{=}5$"),
         ("fed_a1_E5", "FedAvg $\\alpha{=}1$, $E{=}5$"),
         ("fed_a0.5_E5", "FedAvg $\\alpha{=}0.5$, $E{=}5$"),
         ("fed_a0.1_E5", "FedAvg $\\alpha{=}0.1$, $E{=}5$")]


def rows(name):
    with open(f"{RES}/{name}") as f:
        return list(csv.DictReader(f))


perf = rows("performance.csv")
stab = rows("stability.csv")
expl = rows("explanations.csv")
lg = rows("local_global.csv")


def ms(vals, dec=3, scale=1.0):
    v = np.array(vals, float) * scale
    return f"${v.mean():.{dec}f} \\pm {v.std():.{dec}f}$"


def pstat(ds, cond, met, dec=3, scale=1.0):
    return ms([r[met] for r in perf
               if r["dataset"] == ds and r["condition"] == cond], dec, scale)


def lstat(ds, cond, met, dec=3, scale=1.0):
    return ms([r[met] for r in lg
               if r["dataset"] == ds and r["condition"] == cond], dec, scale)


print("% ---- Table: accuracy / AUC ----")
for c, lab in CONDS:
    cells = [pstat(ds, c, "acc") for ds in DS] + \
            [pstat(ds, c, "auc") for ds in DS]
    print(f"{lab} & " + " & ".join(cells) + r" \\")

print("% ---- Table: ECE / overconfidence (x100) ----")
for c, lab in CONDS:
    cells = [pstat(ds, c, "ece", 2, 100) for ds in DS] + \
            [pstat(ds, c, "overconf", 2, 100) for ds in DS]
    print(f"{lab} & " + " & ".join(cells) + r" \\")

print("% ---- Table: stability (agreement, churn x100) ----")
for c, lab in CONDS:
    cells = []
    for ds in DS:
        r = [x for x in stab if x["dataset"] == ds and x["condition"] == c][0]
        cells.append(f"${float(r['agree_mean']):.3f} \\pm "
                     f"{float(r['agree_std']):.3f}$")
    for ds in DS:
        r = [x for x in stab if x["dataset"] == ds and x["condition"] == c][0]
        if c == "central":
            cells.append("--")
        else:
            cells.append(f"${100*float(r['churn_mean']):.2f} \\pm "
                         f"{100*float(r['churn_std']):.2f}$")
    print(f"{lab} & " + " & ".join(cells) + r" \\")

print("% ---- Table: explanation agreement (within top5, spearman) ----")
for c, lab in CONDS:
    cells = []
    for met in ["within_top5", "within_spearman"]:
        for ds in DS:
            r = [x for x in expl if x["dataset"] == ds
                 and x["condition"] == c][0]
            cells.append(f"${float(r[met+'_mean']):.3f} \\pm "
                         f"{float(r[met+'_std']):.3f}$")
    print(f"{lab} & " + " & ".join(cells) + r" \\")

print("% ---- Table: fed vs centralized explanation agreement ----")
for c, lab in CONDS[1:]:
    cells = []
    for met in ["vscent_top5", "vscent_cosine"]:
        for ds in DS:
            r = [x for x in expl if x["dataset"] == ds
                 and x["condition"] == c][0]
            cells.append(f"${float(r[met+'_mean']):.3f} \\pm "
                         f"{float(r[met+'_std']):.3f}$")
    print(f"{lab} & " + " & ".join(cells) + r" \\")

print("% ---- Table: local/global (dis x100, cosine) ----")
for c, lab in CONDS[1:]:
    cells = [lstat(ds, c, "dis_mean", 2, 100) for ds in DS] + \
            [lstat(ds, c, "expl_cos_mean", 3) for ds in DS]
    print(f"{lab} & " + " & ".join(cells) + r" \\")

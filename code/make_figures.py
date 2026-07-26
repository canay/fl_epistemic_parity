"""Publication figures (PDF + PNG, 300 dpi, colorblind-safe, sans serif)."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
import fedlab as F

RES = str(ROOT / "results")
FIG = str(ROOT / "figures")

plt.rcParams.update({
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
})
# Okabe-Ito
COL = {"adult": "#0072B2", "bank_marketing": "#D55E00", "credit_g": "#009E73"}
LBL = {"adult": "Adult", "bank_marketing": "Bank", "credit_g": "Credit-G"}
SEV = ["iid", "a10", "a1", "a0.5", "a0.1"]
SEVLBL = ["IID", r"$\alpha$=10", r"$\alpha$=1", r"$\alpha$=0.5", r"$\alpha$=0.1"]
X = np.arange(len(SEV))


def read_csv(name):
    with open(f"{RES}/{name}") as f:
        return list(csv.DictReader(f))


perf = read_csv("performance.csv")
stab = read_csv("stability.csv")
expl = read_csv("explanations.csv")
lg = read_csv("local_global.csv")


def perf_stat(ds, cond, metric):
    v = [float(r[metric]) for r in perf
         if r["dataset"] == ds and r["condition"] == cond]
    return np.mean(v), np.std(v)


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("saved", name)


# ---------------- (a) accuracy parity vs ECE gap ----------------
fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6), sharex=True)
for j, E in enumerate([1, 5]):
    for ds in F.DATASETS:
        ca, _ = perf_stat(ds, "central", "acc")
        ce, _ = perf_stat(ds, "central", "ece")
        accs, asd, eces, esd = [], [], [], []
        for s in SEV:
            m, sd = perf_stat(ds, f"fed_{s}_E{E}", "acc")
            accs.append(100 * (m - ca)); asd.append(100 * sd)
            m, sd = perf_stat(ds, f"fed_{s}_E{E}", "ece")
            eces.append(100 * (m - ce)); esd.append(100 * sd)
        for i, (vals, sds) in enumerate([(accs, asd), (eces, esd)]):
            ax = axes[i, j]
            ax.errorbar(X, vals, yerr=sds, color=COL[ds], marker="o",
                        ms=3.5, lw=1.3, capsize=2, label=LBL[ds])
    for i in range(2):
        axes[i, j].axhline(0, color="0.4", lw=0.8, ls=":")
axes[0, 0].set_ylabel(r"$\Delta$ accuracy vs centralized (pp)")
axes[1, 0].set_ylabel(r"$\Delta$ ECE vs centralized (pp)")
for j, E in enumerate([1, 5]):
    axes[0, j].text(0.03, 0.06, f"E = {E}", transform=axes[0, j].transAxes)
    axes[1, j].text(0.03, 0.9, f"E = {E}", transform=axes[1, j].transAxes)
    axes[1, j].set_xticks(X, SEVLBL)
    axes[1, j].set_xlabel("data heterogeneity (increasing)")
axes[0, 0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.12))
fig.align_ylabels()
save(fig, "fig_parity_gap")

# ---------------- (b) explanation agreement vs severity ----------------
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
for ax, met, lab in [(axes[0], "within_top5_mean", "cross-seed top-5 overlap"),
                     (axes[1], "within_spearman_mean",
                      "cross-seed Spearman correlation")]:
    for ds in F.DATASETS:
        cref = [float(r[met]) for r in expl
                if r["dataset"] == ds and r["condition"] == "central"][0]
        ax.axhline(cref, color=COL[ds], lw=0.9, ls=":", alpha=0.8)
        for E, lsty in [(1, "-"), (5, "--")]:
            ys, sds = [], []
            for s in SEV:
                row = [r for r in expl if r["dataset"] == ds
                       and r["condition"] == f"fed_{s}_E{E}"][0]
                ys.append(float(row[met]))
                sds.append(float(row[met.replace("_mean", "_std")]))
            ax.errorbar(X, ys, yerr=sds, color=COL[ds], ls=lsty, marker="o",
                        ms=3, lw=1.2, capsize=2,
                        label=f"{LBL[ds]}, E={E}")
    ax.set_xticks(X, SEVLBL)
    ax.set_xlabel("data heterogeneity (increasing)")
    ax.set_ylabel(lab)
axes[0].legend(frameon=False, ncol=1, fontsize=6.8, loc="lower left")
save(fig, "fig_expl_agreement")

# ---------------- (c) prediction agreement / churn ----------------
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
for ds in F.DATASETS:
    cagree = [float(r["agree_mean"]) for r in stab
              if r["dataset"] == ds and r["condition"] == "central"][0]
    axes[0].axhline(cagree, color=COL[ds], lw=0.9, ls=":", alpha=0.8)
    for E, lsty in [(1, "-"), (5, "--")]:
        a, asd, c, csd = [], [], [], []
        for s in SEV:
            row = [r for r in stab if r["dataset"] == ds
                   and r["condition"] == f"fed_{s}_E{E}"][0]
            a.append(float(row["agree_mean"])); asd.append(float(row["agree_std"]))
            c.append(100 * float(row["churn_mean"]))
            csd.append(100 * float(row["churn_std"]))
        axes[0].errorbar(X, a, yerr=asd, color=COL[ds], ls=lsty, marker="o",
                         ms=3, lw=1.2, capsize=2, label=f"{LBL[ds]}, E={E}")
        axes[1].errorbar(X, c, yerr=csd, color=COL[ds], ls=lsty, marker="o",
                         ms=3, lw=1.2, capsize=2)
axes[0].set_ylabel("cross-seed prediction agreement")
axes[1].set_ylabel("prediction churn vs centralized (%)")
for ax in axes:
    ax.set_xticks(X, SEVLBL)
    ax.set_xlabel("data heterogeneity (increasing)")
axes[0].legend(frameon=False, fontsize=6.8, loc="lower left")
save(fig, "fig_churn")

# ---------------- (d) local/global disagreement ----------------
def lg_stat(ds, cond, metric):
    v = [float(r[metric]) for r in lg
         if r["dataset"] == ds and r["condition"] == cond]
    return np.mean(v), np.std(v)


fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
for ds in F.DATASETS:
    for E, lsty in [(1, "-"), (5, "--")]:
        d, dsd, e, esd = [], [], [], []
        for s in SEV:
            m, sd = lg_stat(ds, f"fed_{s}_E{E}", "dis_mean")
            d.append(100 * m); dsd.append(100 * sd)
            m, sd = lg_stat(ds, f"fed_{s}_E{E}", "expl_cos_mean")
            e.append(m); esd.append(sd)
        axes[0].errorbar(X, d, yerr=dsd, color=COL[ds], ls=lsty, marker="o",
                         ms=3, lw=1.2, capsize=2, label=f"{LBL[ds]}, E={E}")
        axes[1].errorbar(X, e, yerr=esd, color=COL[ds], ls=lsty, marker="o",
                         ms=3, lw=1.2, capsize=2)
axes[0].set_ylabel("client vs global prediction\ndisagreement (% of test set)")
axes[1].set_ylabel("client vs global explanation\nagreement (cosine)")
for ax in axes:
    ax.set_xticks(X, SEVLBL)
    ax.set_xlabel("data heterogeneity (increasing)")
axes[0].legend(frameon=False, fontsize=6.8, loc="upper left")
save(fig, "fig_local_global")
print("all figures done")

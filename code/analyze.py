"""Compute all epistemic-parity metrics from raw unit files.

Outputs (results/):
  performance.csv      per unit: acc, auc, ece, mean_conf, overconf, brier
  stability.csv        per condition: cross-seed agreement, churn vs centralized
  explanations.csv     per condition: within-condition cross-seed explanation
                       agreement + fed-vs-centralized agreement (matched seeds)
  local_global.csv     per FedAvg unit: client/global prediction disagreement,
                       client-vs-global explanation agreement
  stats_tests.csv      Wilcoxon / Friedman tests
  results_summary.json headline numbers
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as st
from sklearn.metrics import roc_auc_score

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
import fedlab as F

RAW = str(ROOT / "results" / "raw")
RES = str(ROOT / "results")
TOPKS = (3, 5)


def ece(conf, correct, bins=F.ECE_BINS):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    n = len(conf)
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() == 0:
            continue
        e += m.sum() / n * abs(conf[m].mean() - correct[m].mean())
    return e


def group_attr(ig, groups):
    """Aggregate encoded-feature IG to original features (sum within group)."""
    out = np.zeros((ig.shape[0], len(groups)), dtype=np.float64)
    for j, g in enumerate(groups):
        out[:, j] = ig[:, g].sum(axis=1)
    return out


def _ranks(A):
    """Row-wise ranks (ordinal; float attributions make ties negligible)."""
    order = np.argsort(A, axis=1)
    r = np.empty_like(order)
    n, d = A.shape
    rows = np.arange(n)[:, None]
    r[rows, order] = np.arange(d)[None, :]
    return r.astype(np.float64)


def attr_agreement(A, B):
    """Per-instance agreement between attribution matrices (n, d), vectorized."""
    n, d = A.shape
    res = {}
    absA, absB = np.abs(A), np.abs(B)
    for k in TOPKS:
        ia = np.argpartition(-absA, k - 1, axis=1)[:, :k]
        ib = np.argpartition(-absB, k - 1, axis=1)[:, :k]
        ma = np.zeros((n, d), bool)
        mb = np.zeros((n, d), bool)
        rows = np.arange(n)[:, None]
        ma[rows, ia] = True
        mb[rows, ib] = True
        res[f"top{k}"] = (ma & mb).sum(1) / k
    ra, rb = _ranks(A), _ranks(B)
    ra -= ra.mean(1, keepdims=True)
    rb -= rb.mean(1, keepdims=True)
    denom = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    res["spearman"] = np.where(denom > 0, (ra * rb).sum(1) / denom, 0.0)
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    res["cosine"] = np.where((na > 0) & (nb > 0),
                             (A * B).sum(1) / (na * nb + 1e-30), 0.0)
    res["sign"] = (np.sign(A) == np.sign(B)).mean(1)
    return {k: float(v.mean()) for k, v in res.items()}


def main():
    datasets = {ds: F.load_dataset(ds) for ds in F.DATASETS}
    conds = F.condition_list()
    units = {}
    for ds in F.DATASETS:
        for cond, part, E in conds:
            for s in range(F.N_SEEDS):
                d = np.load(f"{RAW}/{ds}__{cond}__s{s}.npz")
                units[(ds, cond, s)] = d

    # ---------------- performance ----------------
    perf_rows = []
    perf = {}
    for (ds, cond, s), d in units.items():
        y = datasets[ds]["y_test"]
        P = d["test_proba"].astype(np.float64)
        pred = P.argmax(1)
        conf = P.max(1)
        acc = float((pred == y).mean())
        auc = float(roc_auc_score(y, P[:, 1]))
        e = float(ece(conf, (pred == y).astype(float)))
        mc = float(conf.mean())
        info = json.loads(str(d["info_json"]))
        row = dict(dataset=ds, condition=cond, seed=s, acc=acc, auc=auc,
                   ece=e, mean_conf=mc, overconf=mc - acc,
                   brier=float(np.mean((P[:, 1] - y) ** 2)),
                   best_round=info["best_round"], seconds=info["seconds"])
        perf_rows.append(row)
        perf[(ds, cond, s)] = row
    with open(f"{RES}/performance.csv", "w") as f:
        keys = list(perf_rows[0])
        f.write(",".join(keys) + "\n")
        for r in perf_rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")

    # ---------------- prediction stability ----------------
    stab_rows = []
    for ds in F.DATASETS:
        for cond, part, E in conds:
            preds = [units[(ds, cond, s)]["test_proba"].argmax(1)
                     for s in range(F.N_SEEDS)]
            pair = [float((preds[a] == preds[b]).mean())
                    for a, b in itertools.combinations(range(F.N_SEEDS), 2)]
            cpreds = [units[(ds, "central", s)]["test_proba"].argmax(1)
                      for s in range(F.N_SEEDS)]
            churn = [float((preds[s] != cpreds[s]).mean())
                     for s in range(F.N_SEEDS)]
            stab_rows.append(dict(
                dataset=ds, condition=cond,
                agree_mean=np.mean(pair), agree_std=np.std(pair),
                churn_mean=np.mean(churn), churn_std=np.std(churn),
                pair_min=np.min(pair)))
    with open(f"{RES}/stability.csv", "w") as f:
        keys = list(stab_rows[0])
        f.write(",".join(keys) + "\n")
        for r in stab_rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")

    # ---------------- explanation agreement ----------------
    expl_rows = []
    expl_seedwise = {}   # for stats tests: (ds,cond) -> per-pair top5 list
    for ds in F.DATASETS:
        groups = datasets[ds]["groups"]
        G = {(cond, s): group_attr(units[(ds, cond, s)]["ig"].astype(np.float64),
                                   groups)
             for cond, _, _ in conds for s in range(F.N_SEEDS)}
        for cond, part, E in conds:
            within = {m: [] for m in ["top3", "top5", "spearman", "cosine", "sign"]}
            for a, b in itertools.combinations(range(F.N_SEEDS), 2):
                r = attr_agreement(G[(cond, a)], G[(cond, b)])
                for m in within:
                    within[m].append(r[m])
            vs_cent = {m: [] for m in within}
            if cond != "central":
                for s in range(F.N_SEEDS):
                    r = attr_agreement(G[(cond, s)], G[("central", s)])
                    for m in vs_cent:
                        vs_cent[m].append(r[m])
            row = dict(dataset=ds, condition=cond)
            for m in within:
                row[f"within_{m}_mean"] = np.mean(within[m])
                row[f"within_{m}_std"] = np.std(within[m])
                row[f"vscent_{m}_mean"] = (np.mean(vs_cent[m])
                                           if vs_cent[m] else np.nan)
                row[f"vscent_{m}_std"] = (np.std(vs_cent[m])
                                          if vs_cent[m] else np.nan)
            expl_rows.append(row)
            expl_seedwise[(ds, cond)] = dict(
                within_top5=within["top5"], vscent_top5=vs_cent["top5"],
                within_spear=within["spearman"], vscent_cos=vs_cent["cosine"])
    with open(f"{RES}/explanations.csv", "w") as f:
        keys = list(expl_rows[0])
        f.write(",".join(keys) + "\n")
        for r in expl_rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")

    # ---------------- local / global disagreement ----------------
    lg_rows = []
    for ds in F.DATASETS:
        groups = datasets[ds]["groups"]
        for cond, part, E in conds:
            if cond == "central":
                continue
            for s in range(F.N_SEEDS):
                d = units[(ds, cond, s)]
                gpred = d["test_proba"].argmax(1)
                cpred = d["client_pred"]
                sizes = d["client_sizes"].astype(np.float64)
                w = sizes / sizes.sum()
                dis = (cpred != gpred[None, :]).mean(axis=1)
                gig = group_attr(d["ig"].astype(np.float64), groups)
                cos_list, top5_list = [], []
                for j in range(F.K):
                    cg = group_attr(d["client_ig"][j].astype(np.float64), groups)
                    r = attr_agreement(cg, gig)
                    cos_list.append(r["cosine"])
                    top5_list.append(r["top5"])
                lg_rows.append(dict(
                    dataset=ds, condition=cond, seed=s,
                    dis_mean=float(dis.mean()),
                    dis_weighted=float((dis * w).sum()),
                    dis_max=float(dis.max()),
                    expl_cos_mean=float(np.mean(cos_list)),
                    expl_cos_weighted=float(np.sum(np.array(cos_list) * w)),
                    expl_top5_mean=float(np.mean(top5_list))))
    with open(f"{RES}/local_global.csv", "w") as f:
        keys = list(lg_rows[0])
        f.write(",".join(keys) + "\n")
        for r in lg_rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")

    # ---------------- statistics ----------------
    tests = []

    def seedvals(metric, cond):
        return np.array([perf[(ds, cond, s)][metric]
                         for ds in F.DATASETS for s in range(F.N_SEEDS)])

    # Wilcoxon (paired by dataset x seed, n=15): centralized vs each fed cond
    for cond, _, _ in conds:
        if cond == "central":
            continue
        for metric in ["acc", "auc", "ece", "overconf"]:
            a, b = seedvals(metric, "central"), seedvals(metric, cond)
            try:
                w = st.wilcoxon(a, b)
                tests.append(dict(test="wilcoxon_vs_central", condition=cond,
                                  metric=metric, stat=float(w.statistic),
                                  p=float(w.pvalue),
                                  central_mean=float(a.mean()),
                                  cond_mean=float(b.mean())))
            except ValueError:
                pass

    # Friedman across alpha severity (E fixed), blocks = dataset x seed
    for E in F.LOCAL_EPOCHS:
        clist = [f"fed_iid_E{E}"] + [f"fed_a{a:g}_E{E}" for a in F.ALPHAS]
        for metric in ["ece", "acc"]:
            mat = [seedvals(metric, c) for c in clist]
            fr = st.friedmanchisquare(*mat)
            tests.append(dict(test=f"friedman_alpha_E{E}", condition="|".join(clist),
                              metric=metric, stat=float(fr.statistic),
                              p=float(fr.pvalue), central_mean=np.nan,
                              cond_mean=np.nan))
    # Friedman for explanation within-top5 across alpha (blocks = ds x seedpair)
    for E in F.LOCAL_EPOCHS:
        clist = [f"fed_iid_E{E}"] + [f"fed_a{a:g}_E{E}" for a in F.ALPHAS]
        mat = [np.array([v for ds in F.DATASETS
                         for v in expl_seedwise[(ds, c)]["within_top5"]])
               for c in clist]
        fr = st.friedmanchisquare(*mat)
        tests.append(dict(test=f"friedman_alpha_E{E}", condition="|".join(clist),
                          metric="within_top5", stat=float(fr.statistic),
                          p=float(fr.pvalue), central_mean=np.nan,
                          cond_mean=np.nan))
    # Wilcoxon E1 vs E5 at each alpha for ECE and local-global disagreement
    lg = {}
    for r in lg_rows:
        lg.setdefault((r["dataset"], r["condition"]), []).append(r["dis_mean"])
    for a in ["iid"] + [f"a{x:g}" for x in F.ALPHAS]:
        c1, c5 = f"fed_{a}_E1", f"fed_{a}_E5"
        x = seedvals("ece", c1)
        yv = seedvals("ece", c5)
        w = st.wilcoxon(x, yv)
        tests.append(dict(test="wilcoxon_E1_vs_E5", condition=a, metric="ece",
                          stat=float(w.statistic), p=float(w.pvalue),
                          central_mean=float(x.mean()),
                          cond_mean=float(yv.mean())))
        x = np.array([v for ds in F.DATASETS for v in lg[(ds, c1)]])
        yv = np.array([v for ds in F.DATASETS for v in lg[(ds, c5)]])
        w = st.wilcoxon(x, yv)
        tests.append(dict(test="wilcoxon_E1_vs_E5", condition=a,
                          metric="local_global_dis", stat=float(w.statistic),
                          p=float(w.pvalue), central_mean=float(x.mean()),
                          cond_mean=float(yv.mean())))
    with open(f"{RES}/stats_tests.csv", "w") as f:
        keys = list(tests[0])
        f.write(",".join(keys) + "\n")
        for r in tests:
            f.write(",".join(str(r[k]) for k in keys) + "\n")

    # ---------------- summary json ----------------
    def cond_perf(metric, cond):
        return {ds: dict(
            mean=float(np.mean([perf[(ds, cond, s)][metric]
                                for s in range(F.N_SEEDS)])),
            std=float(np.std([perf[(ds, cond, s)][metric]
                              for s in range(F.N_SEEDS)])))
            for ds in F.DATASETS}

    summary = dict(
        n_units=len(units),
        conditions=[c for c, _, _ in conds],
        perf={m: {c: cond_perf(m, c) for c, _, _ in conds}
              for m in ["acc", "auc", "ece", "mean_conf", "overconf"]},
        stability={f"{r['dataset']}|{r['condition']}":
                   dict(agree=r["agree_mean"], churn=r["churn_mean"])
                   for r in stab_rows},
        explanations={f"{r['dataset']}|{r['condition']}":
                      dict(within_top5=r["within_top5_mean"],
                           within_spearman=r["within_spearman_mean"],
                           within_cosine=r["within_cosine_mean"],
                           vscent_top5=r["vscent_top5_mean"],
                           vscent_cosine=r["vscent_cosine_mean"])
                      for r in expl_rows},
        local_global={})
    for (dsc), vals in sorted(
            {(r["dataset"], r["condition"]): None for r in lg_rows}.items()):
        rows = [r for r in lg_rows if (r["dataset"], r["condition"]) == dsc]
        summary["local_global"]["|".join(dsc)] = dict(
            dis_mean=float(np.mean([r["dis_mean"] for r in rows])),
            dis_std=float(np.std([r["dis_mean"] for r in rows])),
            expl_cos=float(np.mean([r["expl_cos_mean"] for r in rows])),
            expl_top5=float(np.mean([r["expl_top5_mean"] for r in rows])))
    json.dump(summary, open(f"{RES}/results_summary.json", "w"), indent=1,
              default=float)
    print("analysis complete:", len(units), "units")


if __name__ == "__main__":
    main()

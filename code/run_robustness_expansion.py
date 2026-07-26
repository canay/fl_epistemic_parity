"""Robustness expansion (f04) for the epistemic-parity audit.

Broadens the audit beyond the single 1x32 MLP, the single label-skew regime, and
the 10-client setting, to answer the main external-validity question: does the
accuracy-vs-epistemic dissociation hold across architectures, heterogeneity
types, and client scale? Pure-numpy, CPU, fully seeded, resumable. Reuses the
metric/IG/agreement machinery from run_fl_baseline_expansion (imported as B) and
writes the same raw npz schema plus an aggregate CSV.

Axes:
  - architecture: hidden-layer configs [32], [64,32], [128]
  - heterogeneity: iid, Dirichlet label skew (dir), quantity skew (qty),
    feature skew (feat)
  - scale: K in {10, 50} clients

Run from the repository root:
  python code/run_robustness_expansion.py --out-dir results/robustness_expansion
"""
from __future__ import annotations

import os
# Pin BLAS to a single thread before numpy is imported: with many small matrices
# and several concurrent processes, multi-threaded BLAS oversubscribes cores and
# can deadlock. Single-thread is also faster here and keeps results identical.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
import run_fl_baseline_expansion as B  # shared constants + metric/IG machinery

DATASETS = B.DATASETS
DS_OFF = B.DS_OFF
LR, WD, ROUNDS = B.LR, B.WD, 40
VAL_FRAC = B.VAL_FRAC
QTY_BETA = 0.3  # Dirichlet concentration for client-size (quantity) skew


# --------------------------- generalized MLP --------------------------------
class GMLP:
    """MLP with arbitrary hidden layers (ReLU), 2-logit softmax output."""

    def __init__(self, d: int, hidden: Tuple[int, ...], rng: Optional[np.random.Generator] = None):
        rng = rng or np.random.default_rng(0)
        self.sizes = [d] + list(hidden) + [2]
        self.W: List[np.ndarray] = []
        self.b: List[np.ndarray] = []
        for i in range(len(self.sizes) - 1):
            n_in, n_out = self.sizes[i], self.sizes[i + 1]
            self.W.append(rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out)))
            self.b.append(np.zeros(n_out))

    def get_params(self) -> List[np.ndarray]:
        return [a.copy() for a in self.W] + [a.copy() for a in self.b]

    def set_params(self, p: List[np.ndarray]) -> None:
        L = len(self.W)
        self.W = [a.copy() for a in p[:L]]
        self.b = [a.copy() for a in p[L:]]

    def logits(self, X: np.ndarray) -> np.ndarray:
        a = X
        L = len(self.W)
        for i in range(L):
            z = a @ self.W[i] + self.b[i]
            a = np.maximum(z, 0.0) if i < L - 1 else z
        return a

    def proba(self, X: np.ndarray) -> np.ndarray:
        z = self.logits(X)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.proba(X).argmax(axis=1)

    def gradients(self, Xb: np.ndarray, yb: np.ndarray, logit_offset: Optional[np.ndarray] = None) -> List[np.ndarray]:
        L = len(self.W)
        acts = [Xb]
        zs: List[np.ndarray] = []
        a = Xb
        for i in range(L):
            z = a @ self.W[i] + self.b[i]
            zs.append(z)
            if i < L - 1:
                a = np.maximum(z, 0.0)
                acts.append(a)
        out = zs[-1]
        if logit_offset is not None:
            out = out + logit_offset
        out = out - out.max(axis=1, keepdims=True)
        P = np.exp(out)
        P = P / P.sum(axis=1, keepdims=True)
        m = len(yb)
        g = P.copy()
        g[np.arange(m), yb] -= 1.0
        g /= m
        gW = [None] * L
        gb = [None] * L
        for i in range(L - 1, -1, -1):
            gW[i] = acts[i].T @ g + WD * self.W[i]
            gb[i] = g.sum(axis=0)
            if i > 0:
                g = (g @ self.W[i].T) * (zs[i - 1] > 0)
        return gW + gb

    def sgd_epochs(self, X, y, lr, bs, rng, epochs, logit_offset=None) -> int:
        steps = 0
        nparam = 2 * len(self.W)
        for _ in range(epochs):
            idx = rng.permutation(len(y))
            for s in range(0, len(y), bs):
                bidx = idx[s : s + bs]
                grads = self.gradients(X[bidx], y[bidx], logit_offset=logit_offset)
                params = self.get_params()
                for i in range(nparam):
                    params[i] = params[i] - lr * grads[i]
                self.set_params(params)
                steps += 1
        return steps

    def margin_grad(self, X: np.ndarray) -> np.ndarray:
        L = len(self.W)
        a = X
        zs = []
        for i in range(L):
            z = a @ self.W[i] + self.b[i]
            zs.append(z)
            a = np.maximum(z, 0.0) if i < L - 1 else z
        g = np.tile(np.array([-1.0, 1.0]), (X.shape[0], 1))
        for i in range(L - 1, 0, -1):
            g = (g @ self.W[i].T) * (zs[i - 1] > 0)
        return g @ self.W[0].T


# ----------------------------- partitions -----------------------------------
def partition_quantity_skew(y, k, beta, rng, min_size):
    n = len(y)
    for _ in range(50000):
        idx = rng.permutation(n)
        props = rng.dirichlet(beta * np.ones(k))
        cuts = (np.cumsum(props)[:-1] * n).astype(int)
        parts = [np.sort(p) for p in np.split(idx, cuts)]
        if min(len(p) for p in parts) >= min_size:
            return parts
    return [np.sort(p) for p in np.array_split(rng.permutation(n), k)]


def partition_feature_skew(X, y, k, rng, min_size):
    # Project onto a random unit direction (seed-dependent) and split the sorted
    # order into k contiguous chunks, so clients see different feature regions.
    d = X.shape[1]
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction) + 1e-12
    order = np.argsort(X @ direction)
    parts = [np.sort(p) for p in np.array_split(order, k)]
    return parts


# ------------------------------- training -----------------------------------
def train_central(Xtr, ytr, Xval, yval, bs, rng, hidden, epochs=ROUNDS):
    model = GMLP(Xtr.shape[1], hidden, rng=rng)
    best, best_acc, best_round = model.get_params(), -1.0, 0
    for ep in range(1, epochs + 1):
        model.sgd_epochs(Xtr, ytr, LR, bs, rng, 1)
        acc = float((model.predict(Xval) == yval).mean())
        if acc > best_acc:
            best_acc, best, best_round = acc, model.get_params(), ep
    model.set_params(best)
    return model, {"best_val_acc": best_acc, "best_round": best_round}


def train_fedavg(Xtr, ytr, parts, Xval, yval, bs, rng, hidden, local_epochs, rounds=ROUNDS, method="fedavg"):
    d = Xtr.shape[1]
    glob = GMLP(d, hidden, rng=rng)
    sizes = np.array([len(p) for p in parts], dtype=float)
    w = sizes / sizes.sum()
    best, best_acc, best_round, best_clients = glob.get_params(), -1.0, 0, []
    for r in range(1, rounds + 1):
        gp = glob.get_params()
        local_params = []
        for p in parts:
            client = GMLP(d, hidden)
            client.set_params(gp)
            offset = None
            if method == "fedlc":
                counts = np.bincount(ytr[p], minlength=2).astype(float)
                prior = (counts + 1.0) / (counts.sum() + 2.0)
                offset = B.FEDLC_TAU * np.log(prior)
            client.sgd_epochs(Xtr[p], ytr[p], LR, bs, rng, local_epochs, logit_offset=offset)
            local_params.append(client.get_params())
        new = [np.zeros_like(a) for a in gp]
        for wj, cp in zip(w, local_params):
            for i in range(len(new)):
                new[i] += wj * cp[i]
        glob.set_params(new)
        acc = float((glob.predict(Xval) == yval).mean())
        if acc > best_acc:
            best_acc, best, best_round = acc, glob.get_params(), r
            best_clients = [[a.copy() for a in cp] for cp in local_params]
    glob.set_params(best)
    return glob, best_clients, {"best_val_acc": best_acc, "best_round": best_round, "client_sizes": sizes.tolist()}


# ------------------------------ conditions ----------------------------------
@dataclass(frozen=True)
class Cond:
    name: str
    method: str
    regime: str            # iid | dir | qty | feat
    alpha: Optional[float]
    hidden: Tuple[int, ...]
    K: int
    arch_tag: str          # e.g. h32, h64-32, h128


def arch_tag(hidden: Tuple[int, ...]) -> str:
    return "h" + "-".join(str(x) for x in hidden)


def condition_specs() -> List[Cond]:
    specs: List[Cond] = []
    archs = [(32,), (64, 32), (128,)]
    # E1 architecture breadth: central + fedavg {iid, dir a=0.1} per arch.
    for hid in archs:
        t = arch_tag(hid)
        specs.append(Cond(f"central_{t}", "central", "iid", None, hid, 10, t))
        specs.append(Cond(f"fedavg_iid_{t}", "fedavg", "iid", None, hid, 10, t))
        specs.append(Cond(f"fedavg_dir0.1_{t}", "fedavg", "dir", 0.1, hid, 10, t))
    # E2 heterogeneity-type breadth (baseline arch h32, K=10).
    base = (32,)
    bt = arch_tag(base)
    specs.append(Cond(f"fedavg_qty_{bt}", "fedavg", "qty", None, base, 10, bt))
    specs.append(Cond(f"fedavg_feat_{bt}", "fedavg", "feat", None, base, 10, bt))
    # E3 client-scale breadth (K=50, arch h32).
    specs.append(Cond(f"fedavg_iid_{bt}_K50", "fedavg", "iid", None, base, 50, bt))
    specs.append(Cond(f"fedavg_dir0.1_{bt}_K50", "fedavg", "dir", 0.1, base, 50, bt))
    return specs


def make_parts(regime, Xtr, ytr, K, alpha, rng, min_size):
    if regime == "iid":
        return B.partition_iid(ytr, K, rng)
    if regime == "dir":
        parts, _ = B.partition_dirichlet(ytr, K, alpha, rng, min_size)
        return parts
    if regime == "qty":
        return partition_quantity_skew(ytr, K, QTY_BETA, rng, min_size)
    if regime == "feat":
        return partition_feature_skew(Xtr, ytr, K, rng, min_size)
    raise ValueError(regime)


def run_unit(data_dir, raw_dir, spec: Cond, ds: str, seed: int, force: bool):
    out_path = raw_dir / f"{ds}__{spec.name}__s{seed}.npz"
    if out_path.exists() and not force:
        return
    data = B.load_dataset(data_dir, ds)
    Xtr_full, ytr_full = data["X_train"], data["y_train"]
    Xte, yte = data["X_test"], data["y_test"]
    eval_idx = data["eval_idx"]
    rng_val = np.random.default_rng(12345)
    perm = rng_val.permutation(len(ytr_full))
    n_val = int(VAL_FRAC * len(ytr_full))
    Xval, yval = Xtr_full[perm[:n_val]], ytr_full[perm[:n_val]]
    Xtr, ytr = Xtr_full[perm[n_val:]], ytr_full[perm[n_val:]]
    rng = np.random.default_rng(1000 * seed + DS_OFF[ds])
    bs = B.BATCH[ds]
    baseline = Xtr.mean(axis=0)
    Xev = Xte[eval_idx]
    min_size = max(2, B.MIN_PER_CLIENT[ds] * 10 // spec.K)

    t0 = time.perf_counter()
    if spec.method == "central":
        model, info = train_central(Xtr, ytr, Xval, yval, bs, rng, spec.hidden)
        client_params: List = []
    else:
        parts = make_parts(spec.regime, Xtr, ytr, spec.K, spec.alpha, rng, min_size)
        model, client_params, info = train_fedavg(Xtr, ytr, parts, Xval, yval, bs, rng, spec.hidden, 5, method=spec.method)

    out: Dict[str, object] = {}
    out["test_proba"] = model.proba(Xte).astype(np.float32)
    out["ig"] = B.integrated_gradients(model, Xev, baseline).astype(np.float32)
    if client_params:
        cm = GMLP(Xtr.shape[1], spec.hidden)
        cpred = np.zeros((len(client_params), len(yte)), dtype=np.int8)
        cig = np.zeros((len(client_params), len(eval_idx), Xtr.shape[1]), dtype=np.float32)
        for jj, cp in enumerate(client_params):
            cm.set_params(cp)
            cpred[jj] = cm.predict(Xte)
            cig[jj] = B.integrated_gradients(cm, Xev, baseline).astype(np.float32)
        out["client_pred"] = cpred
        out["client_ig"] = cig
    info.update({
        "dataset": ds, "condition": spec.name, "seed": seed, "method": spec.method,
        "regime": spec.regime, "alpha": spec.alpha, "arch": spec.arch_tag, "K": spec.K,
        "hidden": list(spec.hidden), "seconds": round(time.perf_counter() - t0, 3),
        "n_eval": int(len(eval_idx)),
    })
    out["info_json"] = json.dumps(info, sort_keys=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)
    print(f"  ran {ds}/{spec.name}/s{seed} acc_val={info['best_val_acc']:.3f} ({info['seconds']}s)")


# ------------------------------- analysis -----------------------------------
def cross_seed(arrs_pred: List[np.ndarray]) -> float:
    vals = []
    for i in range(len(arrs_pred)):
        for j in range(i + 1, len(arrs_pred)):
            vals.append(float((arrs_pred[i] == arrs_pred[j]).mean()))
    return float(np.mean(vals)) if vals else float("nan")


def analyze(out_dir: Path, data_dir: Path, specs: List[Cond], seeds: List[int]) -> None:
    raw_dir = out_dir / "raw"
    units = {}
    for p in sorted(raw_dir.glob("*.npz")):
        ds, cond, st = p.stem.split("__")
        units[(ds, cond, int(st.lstrip("s")))] = np.load(p)
    ycache = {ds: B.load_dataset(data_dir, ds)["y_test"] for ds in DATASETS}
    gcache = {ds: B.load_dataset(data_dir, ds)["groups"] for ds in DATASETS}
    by_name = {c.name: c for c in specs}
    rows = []
    for ds in DATASETS:
        y = ycache[ds]
        groups = gcache[ds]
        for c in specs:
            seeds_present = [s for s in seeds if (ds, c.name, s) in units]
            if not seeds_present:
                continue
            accs, aucs, eces, overs, churns = [], [], [], [], []
            vsc_top5, vsc_cos, locdis, locexpl = [], [], [], []
            preds = []
            igs = []
            central_name = f"central_{c.arch_tag}"
            for s in seeds_present:
                d = units[(ds, c.name, s)]
                P = d["test_proba"].astype(float)
                pred = P.argmax(1)
                conf = P.max(1)
                correct = (pred == y).astype(float)
                accs.append(float(correct.mean()))
                aucs.append(float(roc_auc_score(y, P[:, 1])))
                eces.append(B.ece(conf, correct))
                overs.append(float(conf.mean() - correct.mean()))
                preds.append(pred)
                igs.append(B.group_attr(d["ig"].astype(float), groups))
                if c.method != "central" and (ds, central_name, s) in units:
                    cd = units[(ds, central_name, s)]
                    cpred = cd["test_proba"].astype(float).argmax(1)
                    churns.append(float((pred != cpred).mean()))
                    ag = B.attr_agreement(B.group_attr(d["ig"].astype(float), groups),
                                          B.group_attr(cd["ig"].astype(float), groups))
                    vsc_top5.append(ag["top5"])
                    vsc_cos.append(ag["cosine"])
                if "client_pred" in d:
                    cp = d["client_pred"]
                    gi = B.group_attr(d["ig"].astype(float), groups)
                    dis = float(np.mean([(cp[k] != pred).mean() for k in range(cp.shape[0])]))
                    locdis.append(dis)
                    cig = d["client_ig"].astype(float)
                    coss = [B.attr_agreement(B.group_attr(cig[k], groups), gi)["cosine"] for k in range(cig.shape[0])]
                    locexpl.append(float(np.mean(coss)))
            # cross-seed agreement + IG top5
            csa = cross_seed(preds)
            cs_top5 = []
            for i in range(len(igs)):
                for j in range(i + 1, len(igs)):
                    cs_top5.append(B.attr_agreement(igs[i], igs[j])["top5"])
            cs_top5v = float(np.mean(cs_top5)) if cs_top5 else float("nan")

            def ms(v):
                a = np.array(v, dtype=float)
                return (float(a.mean()), float(a.std())) if len(a) else (float("nan"), float("nan"))

            row = {"dataset": ds, "condition": c.name, "method": c.method, "regime": c.regime,
                   "arch": c.arch_tag, "K": c.K, "n": len(seeds_present)}
            for nm, v in [("acc", accs), ("auc", aucs), ("ece", eces), ("overconf", overs),
                          ("churn_vs_central", churns), ("vscent_top5", vsc_top5),
                          ("vscent_cosine", vsc_cos), ("local_dis", locdis), ("local_expl_cos", locexpl)]:
                m, sd = ms(v)
                row[f"{nm}_mean"] = m
                row[f"{nm}_std"] = sd
            row["cross_seed_agreement"] = csa
            row["cross_seed_top5"] = cs_top5v
            rows.append(row)
    out_csv = out_dir / "robustness_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_csv} ({len(rows)} condition rows)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "robustness_expansion")
    ap.add_argument("--data-dir", type=Path, default=B.DEFAULT_DATA_DIR)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    specs = condition_specs()
    seeds = list(range(args.seeds))
    raw_dir = args.out_dir / "raw"
    if not args.analyze_only:
        for ds in DATASETS:
            for c in specs:
                for s in seeds:
                    run_unit(args.data_dir, raw_dir, c, ds, s, args.force)
    analyze(args.out_dir, args.data_dir, specs, seeds)


if __name__ == "__main__":
    main()

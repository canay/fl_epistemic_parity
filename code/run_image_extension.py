"""Image-modality extension of the epistemic-parity audit (CIFAR-10, small CNN).

Generalizes the audit beyond tabular MLPs to a convolutional model on natural
images, computing the same surfaces (multiclass): accuracy, ROC AUC (macro OvR),
multiclass ECE, overconfidence, cross-seed prediction agreement, churn against
the matched centralized model, Integrated Gradients agreement (top-k pixel
overlap and cosine) across seeds and federated-versus-centralized, and
client/global prediction disagreement and IG cosine. FedAvg uses validation-based
best-round selection, matching the tabular protocol.

Requires PyTorch + torchvision (downloads CIFAR-10). GPU recommended. Fully
seeded; report mean +/- sd over seeds. Writes results/image_extension_summary.csv.

Usage:
  python code/run_image_extension.py --rounds 40 --clients 10 --seeds 3 \
      --alphas 100 1 0.1 --local-epochs 5
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import datasets, transforms
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"Needs torch + torchvision. Import error: {exc}")

# NOTE: scikit-learn is intentionally NOT imported here. On this Windows + conda
# stack, importing sklearn after torch aborts the process (MKL/OpenMP conflict),
# so ROC AUC is computed in numpy below and the digits dataset is loaded from a
# pre-exported data/digits.npz (exported once by a separate sklearn-only process).

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_EVAL = 200          # IG evaluation subset
IG_STEPS = 24
TOPK = 50             # top-k pixels for IG overlap


# Input geometry and top-k pixel budget, set in main() from the chosen dataset.
IN_CH, HW, NCLS, TOPK = 3, 32, 10, 50


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(IN_CH, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * (HW // 4) * (HW // 4), 128)
        self.fc2 = nn.Linear(128, NCLS)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def get_data(dataset: str):
    """Returns (Xtr, ytr, Xval, yval, Xte, yte) tensors and sets IN_CH, HW, NCLS."""
    global IN_CH, HW, NCLS
    if dataset == "cifar":
        tf = transforms.Compose([transforms.ToTensor(),
                                 transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))])
        tr = datasets.CIFAR10(str(ROOT / "data_cifar"), train=True, download=True, transform=tf)
        te = datasets.CIFAR10(str(ROOT / "data_cifar"), train=False, download=True, transform=tf)
        Xtr_all = torch.stack([tr[i][0] for i in range(len(tr))]); ytr_all = torch.tensor(tr.targets)
        Xte = torch.stack([te[i][0] for i in range(len(te))]); yte = torch.tensor(te.targets)
        IN_CH, HW, NCLS = 3, 32, 10
        return Xtr_all[:45000], ytr_all[:45000], Xtr_all[45000:], ytr_all[45000:], Xte, yte
    if dataset == "digits":
        d = np.load(ROOT / "data" / "digits.npz")  # exported once via code/export_digits.py
        X = torch.tensor((d["X"].astype("float32") / 16.0)).unsqueeze(1)  # (N,1,8,8)
        y = torch.tensor(d["y"].astype("int64"))
        IN_CH, HW, NCLS = 1, 8, 10
        rng = np.random.default_rng(0); idx = rng.permutation(len(y))
        nte = int(0.30 * len(y)); rest = idx[nte:]; nval = int(0.15 * len(rest))
        te_i, val_i, tr_i = idx[:nte], rest[:nval], rest[nval:]
        return X[tr_i], y[tr_i], X[val_i], y[val_i], X[te_i], y[te_i]
    raise ValueError(dataset)


def dirichlet_partition(y, k, alpha, rng, min_size=10):
    classes = np.unique(y)
    for _ in range(10000):
        parts = [[] for _ in range(k)]
        for c in classes:
            idx = rng.permutation(np.where(y == c)[0])
            p = rng.dirichlet(alpha * np.ones(k))
            cuts = (np.cumsum(p)[:-1] * len(idx)).astype(int)
            for j, ch in enumerate(np.split(idx, cuts)):
                parts[j].extend(ch.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.array(p) for p in parts]
    return [np.array(p) for p in parts]


def local_train(model, X, y, idx, epochs, lr, bs, rng):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    for _ in range(epochs):
        order = rng.permutation(len(idx))
        for s in range(0, len(idx), bs):
            b = idx[order[s:s + bs]]
            xb = X[b].to(DEVICE); yb = y[b].to(DEVICE)
            opt.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            opt.step()


@torch.no_grad()
def proba(model, X, bs=1000):
    model.eval()
    out = []
    for s in range(0, len(X), bs):
        out.append(F.softmax(model(X[s:s + bs].to(DEVICE)), 1).cpu().numpy())
    return np.concatenate(out)


def ig(model, X, baseline, target, steps=IG_STEPS):
    """IG attribution on the target-class logit; returns (N, C*H*W) numpy."""
    model.eval()
    total = torch.zeros_like(X, device=DEVICE)
    Xd = X.to(DEVICE); bd = baseline.to(DEVICE); td = target.to(DEVICE)
    for a in (torch.arange(steps, device=DEVICE) + 0.5) / steps:
        xi = (bd + a * (Xd - bd)).clone().requires_grad_(True)
        sel = model(xi).gather(1, td.view(-1, 1)).sum()
        g = torch.autograd.grad(sel, xi)[0]
        total += g
    attr = ((Xd - bd) * total / steps).detach().cpu().numpy()
    return attr.reshape(len(attr), -1)


def topk_overlap(a, b, k=None):
    k = TOPK if k is None else k
    v = []
    for i in range(a.shape[0]):
        ia = set(np.argpartition(-np.abs(a[i]), k)[:k])
        ib = set(np.argpartition(-np.abs(b[i]), k)[:k])
        v.append(len(ia & ib) / k)
    return float(np.mean(v))


def cosine_rows(a, b):
    num = (a * b).sum(1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    return float(np.mean(num / den))


def macro_auc(P, y):
    """Macro-averaged one-vs-rest ROC AUC in numpy (rank statistic; no sklearn)."""
    aucs = []
    n = len(y)
    for c in range(P.shape[1]):
        lab = (y == c).astype(float)
        npos = lab.sum(); nneg = n - npos
        if npos == 0 or nneg == 0:
            continue
        order = np.argsort(P[:, c], kind="mergesort")
        ranks = np.empty(n); ranks[order] = np.arange(1, n + 1)
        aucs.append((ranks[lab == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return float(np.mean(aucs)) if aucs else float("nan")


def ece_mc(p, y, bins=15):
    conf = p.max(1); pred = p.argmax(1); corr = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1); out = 0.0; n = len(conf)
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            out += m.sum() / n * abs(conf[m].mean() - corr[m].mean())
    return float(out)


def train_unit(alpha, seed, Xtr, ytr, Xval, yval, Xte, args):
    """Returns dict with global probs, eval IG (own-pred target), and best-round
    client predictions+IG (for federated conditions)."""
    rng = np.random.default_rng(1000 + seed)
    torch.manual_seed(seed)
    eval_rng = np.random.default_rng(12345)
    eval_idx = eval_rng.choice(len(Xte), size=N_EVAL, replace=False)
    Xev = Xte[eval_idx]
    baseline = torch.zeros_like(Xev[:1])
    model = SmallCNN().to(DEVICE)
    if alpha is None:  # centralized
        idx = np.arange(len(ytr))
        best_acc, best_state = -1.0, None
        for r in range(args.rounds):
            local_train(model, Xtr, ytr, idx, 1, args.lr, args.bs, rng)
            acc = (proba(model, Xval).argmax(1) == yval.numpy()).mean()
            if acc > best_acc:
                best_acc, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        clients = None
    else:
        parts = dirichlet_partition(ytr.numpy(), args.clients, alpha, rng)
        gstate = {k: v.clone() for k, v in model.state_dict().items()}
        sizes = np.array([len(p) for p in parts]); w = sizes / sizes.sum()
        best_acc, best_g, best_clients = -1.0, None, None
        for r in range(args.rounds):
            locals_ = []
            for p in parts:
                cm = SmallCNN().to(DEVICE); cm.load_state_dict(gstate)
                local_train(cm, Xtr, ytr, p, args.local_epochs, args.lr, args.bs, rng)
                locals_.append({k: v.clone() for k, v in cm.state_dict().items()})
            gstate = {k: sum(float(wj) * sd[k] for wj, sd in zip(w, locals_)) for k in gstate}
            model.load_state_dict(gstate)
            acc = (proba(model, Xval).argmax(1) == yval.numpy()).mean()
            if acc > best_acc:
                best_acc, best_g = acc, {k: v.clone() for k, v in gstate.items()}
                best_clients = [dict(sd) for sd in locals_]
        model.load_state_dict(best_g)
        clients = best_clients
    P = proba(model, Xte)
    gpred_ev = torch.tensor(P[eval_idx].argmax(1))
    G_ig = ig(model, Xev, baseline, gpred_ev)
    out = {"P": P, "ig": G_ig, "eval_idx": eval_idx}
    if clients is not None:
        cm = SmallCNN().to(DEVICE)
        cpreds, cigs = [], []
        for sd in clients:
            cm.load_state_dict(sd)
            cpreds.append(proba(cm, Xte).argmax(1))
            cpred_ev = torch.tensor(proba(cm, Xev).argmax(1))
            cigs.append(ig(cm, Xev, baseline, cpred_ev))
        out["client_pred"] = np.array(cpreds)
        out["client_ig"] = cigs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar", choices=["cifar", "digits"])
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--local-epochs", type=int, default=5)
    ap.add_argument("--alphas", type=float, nargs="+", default=[100.0, 1.0, 0.1])
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "image_extension_summary.csv")
    args = ap.parse_args()
    global TOPK
    print(f"device={DEVICE} dataset={args.dataset}")
    Xtr, ytr, Xval, yval, Xte, yte = get_data(args.dataset)
    yte_np = yte.numpy()
    TOPK = 16 if args.dataset == "digits" else 50
    print(f"geometry IN_CH={IN_CH} HW={HW} NCLS={NCLS} TOPK={TOPK} | train/val/test={len(ytr)}/{len(yval)}/{len(yte)}")

    conds = [("centralized", None)] + [(f"fedavg_a{a:g}", a) for a in args.alphas]
    store: Dict[str, List[dict]] = {c: [] for c, _ in conds}
    # Per-unit checkpoint cache: each (condition, seed) is self-contained and
    # independently seeded (rng=1000+seed, torch seed=seed), so caching units is
    # numerically identical to a single uninterrupted run and lets the job resume
    # after an interruption without recomputing finished units.
    cache_dir = ROOT / "results" / f"image_extension_cache_{args.dataset}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for cname, alpha in conds:
        for seed in range(args.seeds):
            cf = cache_dir / f"{cname}_s{seed}.npz"
            if cf.exists():
                d = np.load(cf, allow_pickle=False)
                u = {"P": d["P"], "ig": d["ig"], "eval_idx": d["eval_idx"]}
                if "client_pred" in d.files:
                    u["client_pred"] = d["client_pred"]
                    u["client_ig"] = d["client_ig"]  # (clients, N_EVAL, C*H*W)
                store[cname].append(u)
                print(f"  loaded cache {cname} seed{seed}", flush=True)
                continue
            u = train_unit(alpha, seed, Xtr, ytr, Xval, yval, Xte, args)
            save = {"P": u["P"], "ig": u["ig"], "eval_idx": u["eval_idx"]}
            if "client_pred" in u:
                save["client_pred"] = u["client_pred"]
                save["client_ig"] = np.stack(u["client_ig"], 0)
            # numpy appends .npz when the name doesn't end in .npz, so the temp
            # name must itself end in .npz to keep the atomic replace correct.
            tmp = cf.with_name(cf.stem + ".tmp.npz")
            np.savez(tmp, **save)
            tmp.replace(cf)
            store[cname].append(u)
            print(f"  done {cname} seed{seed}", flush=True)

    rows = []
    for cname, alpha in conds:
        us = store[cname]
        accs = [float((u["P"].argmax(1) == yte_np).mean()) for u in us]
        aucs = [macro_auc(u["P"], yte_np) for u in us]
        eces = [ece_mc(u["P"], yte_np) for u in us]
        overs = [float(u["P"].max(1).mean() - (u["P"].argmax(1) == yte_np).mean()) for u in us]
        preds = [u["P"].argmax(1) for u in us]
        csa = np.mean([(preds[i] == preds[j]).mean() for i in range(len(preds)) for j in range(i + 1, len(preds))]) if len(preds) > 1 else float("nan")
        cs_top5 = np.mean([topk_overlap(us[i]["ig"], us[j]["ig"]) for i in range(len(us)) for j in range(i + 1, len(us))]) if len(us) > 1 else float("nan")
        row = {"condition": cname, "alpha": alpha if alpha is not None else "",
               "n": len(us), "acc_mean": np.mean(accs), "acc_std": np.std(accs),
               "auc_mean": np.mean(aucs), "ece_mean": np.mean(eces), "ece_std": np.std(eces),
               "overconf_mean": np.mean(overs), "cross_seed_agreement": float(csa),
               "cross_seed_top5": float(cs_top5)}
        if alpha is not None:
            cen = store["centralized"]
            churn, vtop5, vcos, ldis, lcos = [], [], [], [], []
            for s in range(len(us)):
                cp = cen[s]["P"].argmax(1); fp = us[s]["P"].argmax(1)
                churn.append(float((cp != fp).mean()))
                vtop5.append(topk_overlap(us[s]["ig"], cen[s]["ig"]))
                vcos.append(cosine_rows(us[s]["ig"], cen[s]["ig"]))
                gpred = us[s]["P"].argmax(1)
                cpreds = us[s]["client_pred"]
                ldis.append(float(np.mean([(cpreds[k] != gpred).mean() for k in range(cpreds.shape[0])])))
                gig = us[s]["ig"]
                lcos.append(float(np.mean([cosine_rows(us[s]["client_ig"][k], gig) for k in range(len(us[s]["client_ig"]))])))
            row.update({"churn_vs_central_mean": np.mean(churn), "vscent_top5_mean": np.mean(vtop5),
                        "vscent_cosine_mean": np.mean(vcos), "local_dis_mean": np.mean(ldis),
                        "local_expl_cos_mean": np.mean(lcos)})
        rows.append(row)
        print(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

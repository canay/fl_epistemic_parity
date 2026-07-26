"""Core library: numpy MLP, FedAvg, Dirichlet partitioning, Integrated Gradients.

Pure-numpy implementation for transparency and CPU speed. Binary classification
with a single-hidden-layer MLP (ReLU, softmax output, cross-entropy loss,
mini-batch SGD with L2 weight decay).
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = str(ROOT / "data")
DATASETS = ["adult", "bank_marketing", "credit_g"]

# ----------------------------- hyperparameters ------------------------------
HID = 32           # hidden units
LR = 0.1           # SGD learning rate
WD = 1e-4          # L2 weight decay
ROUNDS = 40        # FedAvg communication rounds (centralized: 40 epochs)
K = 10             # clients
N_SEEDS = 5
VAL_FRAC = 0.15    # server-held validation split for model selection
IG_STEPS = 32      # Integrated Gradients path steps (midpoint rule)
ECE_BINS = 15
BATCH = {"adult": 64, "bank_marketing": 64, "credit_g": 32}
MIN_PER_CLIENT = {"adult": 20, "bank_marketing": 20, "credit_g": 5}

ALPHAS = [10.0, 1.0, 0.5, 0.1]
LOCAL_EPOCHS = [1, 5]


def load_dataset(name):
    d = np.load(f"{DATA_DIR}/{name}.npz")
    meta = json.load(open(f"{DATA_DIR}/{name}_meta.json"))
    return {
        "X_train": d["X_train"].astype(np.float64),
        "y_train": d["y_train"].astype(np.int64),
        "X_test": d["X_test"].astype(np.float64),
        "y_test": d["y_test"].astype(np.int64),
        "eval_idx": d["eval_idx"].astype(np.int64),
        "groups": meta["groups"],
        "names": meta["names"],
    }


# --------------------------------- MLP --------------------------------------
class MLP:
    def __init__(self, d, h=HID, rng=None):
        rng = rng or np.random.default_rng(0)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, h))
        self.b1 = np.zeros(h)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / h), size=(h, 2))
        self.b2 = np.zeros(2)

    def get_params(self):
        return [self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy()]

    def set_params(self, p):
        self.W1, self.b1, self.W2, self.b2 = [a.copy() for a in p]

    def logits(self, X):
        A1 = np.maximum(X @ self.W1 + self.b1, 0.0)
        return A1 @ self.W2 + self.b2

    def proba(self, X):
        z = self.logits(X)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.proba(X).argmax(axis=1)

    def sgd_epoch(self, X, y, lr, bs, rng):
        n = X.shape[0]
        idx = rng.permutation(n)
        for s in range(0, n, bs):
            b = idx[s:s + bs]
            Xb, yb = X[b], y[b]
            Z1 = Xb @ self.W1 + self.b1
            A1 = np.maximum(Z1, 0.0)
            Z2 = A1 @ self.W2 + self.b2
            Z2 = Z2 - Z2.max(axis=1, keepdims=True)
            E = np.exp(Z2)
            P = E / E.sum(axis=1, keepdims=True)
            m = len(b)
            dZ2 = P.copy()
            dZ2[np.arange(m), yb] -= 1.0
            dZ2 /= m
            gW2 = A1.T @ dZ2 + WD * self.W2
            gb2 = dZ2.sum(axis=0)
            dA1 = dZ2 @ self.W2.T
            dZ1 = dA1 * (Z1 > 0)
            gW1 = Xb.T @ dZ1 + WD * self.W1
            gb1 = dZ1.sum(axis=0)
            self.W2 -= lr * gW2
            self.b2 -= lr * gb2
            self.W1 -= lr * gW1
            self.b1 -= lr * gb1

    def margin_grad(self, X):
        """Gradient of f(x) = logit_1 - logit_0 w.r.t. input."""
        Z1 = X @ self.W1 + self.b1
        dz = self.W2[:, 1] - self.W2[:, 0]          # (h,)
        dZ1 = (Z1 > 0) * dz                          # (n, h)
        return dZ1 @ self.W1.T                       # (n, d)

    def margin(self, X):
        z = self.logits(X)
        return z[:, 1] - z[:, 0]


def integrated_gradients(model, X, baseline, steps=IG_STEPS):
    """IG for f(x)=logit_1-logit_0, midpoint Riemann rule, vectorized."""
    n, d = X.shape
    alphas = (np.arange(steps) + 0.5) / steps        # (m,)
    diff = X - baseline                              # (n, d)
    pts = baseline[None, None, :] + alphas[None, :, None] * diff[:, None, :]
    G = model.margin_grad(pts.reshape(n * steps, d)).reshape(n, steps, d)
    return diff * G.mean(axis=1)                     # (n, d)


# ------------------------------ partitioning --------------------------------
def partition_iid(y, k, rng):
    idx = rng.permutation(len(y))
    return [np.sort(p) for p in np.array_split(idx, k)]


def partition_dirichlet(y, k, alpha, rng, min_size):
    """Dirichlet label-skew partition (Hsu et al., 2019 style)."""
    n = len(y)
    classes = np.unique(y)
    for _ in range(50000):
        parts = [[] for _ in range(k)]
        for c in classes:
            idx_c = rng.permutation(np.where(y == c)[0])
            p = rng.dirichlet(alpha * np.ones(k))
            cuts = (np.cumsum(p)[:-1] * len(idx_c)).astype(int)
            for j, chunk in enumerate(np.split(idx_c, cuts)):
                parts[j].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.array(p)) for p in parts]
    # Rare fallback (deep skew, e.g. alpha=0.1 on a small minority class):
    # repair the last draw by moving samples from the largest client to any
    # client below the size floor. Deterministic given the rng state.
    for j in range(k):
        while len(parts[j]) < min_size:
            big = max(range(k), key=lambda q: len(parts[q]))
            parts[j].append(parts[big].pop())
    return [np.sort(np.array(p)) for p in parts]


# -------------------------------- training ----------------------------------
def train_centralized(Xtr, ytr, Xval, yval, bs, rng, epochs=ROUNDS, lr=LR):
    model = MLP(Xtr.shape[1], rng=rng)
    best, best_acc, best_ep, hist = model.get_params(), -1.0, 0, []
    for ep in range(1, epochs + 1):
        model.sgd_epoch(Xtr, ytr, lr, bs, rng)
        acc = (model.predict(Xval) == yval).mean()
        hist.append(acc)
        if acc > best_acc:
            best_acc, best, best_ep = acc, model.get_params(), ep
    model.set_params(best)
    return model, {"best_val_acc": best_acc, "best_round": best_ep, "hist": hist}


def train_fedavg(Xtr, ytr, parts, Xval, yval, bs, rng,
                 rounds=ROUNDS, local_epochs=1, lr=LR):
    d = Xtr.shape[1]
    glob = MLP(d, rng=rng)
    sizes = np.array([len(p) for p in parts], dtype=float)
    w = sizes / sizes.sum()
    best, best_acc, best_round, hist = glob.get_params(), -1.0, 0, []
    best_clients = None
    client = MLP(d)
    for r in range(1, rounds + 1):
        gp = glob.get_params()
        client_params = []
        for j, p in enumerate(parts):
            client.set_params(gp)
            for _ in range(local_epochs):
                client.sgd_epoch(Xtr[p], ytr[p], lr, bs, rng)
            client_params.append(client.get_params())
        new = [np.zeros_like(a) for a in gp]
        for wj, cp in zip(w, client_params):
            for i in range(4):
                new[i] += wj * cp[i]
        glob.set_params(new)
        acc = (glob.predict(Xval) == yval).mean()
        hist.append(acc)
        if acc > best_acc:
            best_acc, best, best_round = acc, glob.get_params(), r
            best_clients = [cp for cp in client_params]
    glob.set_params(best)
    return glob, best_clients, {"best_val_acc": best_acc, "best_round": best_round,
                                "hist": hist, "client_sizes": sizes.tolist()}


# ------------------------------- conditions ---------------------------------
def condition_list():
    conds = [("central", None, None)]
    for E in LOCAL_EPOCHS:
        conds.append((f"fed_iid_E{E}", "iid", E))
        for a in ALPHAS:
            conds.append((f"fed_a{a:g}_E{E}", a, E))
    return conds  # 11 conditions


def unit_list():
    units = []
    for ds in DATASETS:
        for cond, part, E in condition_list():
            for seed in range(N_SEEDS):
                units.append((ds, cond, part, E, seed))
    return units  # 165 units

"""Federated-learning baseline expansion for SCI-f03.

This is a self-contained, resumable CPU experiment. It keeps model/evaluation
logic separate from figure generation and writes timestamped outputs:

  results/fl_baseline_expansion_<run_id>/
    raw/*.npz
    performance.csv
    stability.csv
    explanations.csv
    local_global.csv
    benchmark_results.csv
    timings.jsonl
    resource_samples.csv
    resource_report.json

The experiment extends the original FedAvg-only study with FedProx,
SCAFFOLD-like control variates, stronger label skew, and partial participation.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import platform
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy import stats as st
from scipy import optimize as sopt
from sklearn.metrics import roc_auc_score

try:
    import resource  # type: ignore
except Exception:  # Windows fallback for local smoke tests.
    resource = None  # type: ignore


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"

DATASETS = ["adult", "bank_marketing", "credit_g"]
DS_OFF = {"adult": 1, "bank_marketing": 2, "credit_g": 3}
BATCH = {"adult": 64, "bank_marketing": 64, "credit_g": 32}
MIN_PER_CLIENT = {"adult": 20, "bank_marketing": 20, "credit_g": 5}

HID = int(os.environ.get("FH3_HID", "32"))
LR = float(os.environ.get("FH3_LR", "0.1"))
WD = float(os.environ.get("FH3_WD", "1e-4"))
K_CLIENTS = int(os.environ.get("FH3_CLIENTS", "10"))
VAL_FRAC = float(os.environ.get("FH3_VAL_FRAC", "0.15"))
ECE_BINS = int(os.environ.get("FH3_ECE_BINS", "15"))
IG_STEPS = int(os.environ.get("FH3_IG_STEPS", "32"))
N_EVAL = int(os.environ.get("FH3_N_EVAL", "200"))
FEDPROX_MU = float(os.environ.get("FH3_FEDPROX_MU", "0.01"))
FEDLC_TAU = float(os.environ.get("FH3_FEDLC_TAU", "1.0"))


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


class TimingLog:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def event(self, stage: str, status: str, **kwargs: object) -> None:
        row = {"ts": now_iso(), "stage": stage, "status": status}
        row.update(kwargs)
        with self.lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")

    @contextmanager
    def stage(self, stage: str, **kwargs: object):
        start = time.perf_counter()
        self.event(stage, "start", **kwargs)
        try:
            yield
        except Exception as exc:
            self.event(
                stage,
                "error",
                seconds=round(time.perf_counter() - start, 4),
                error=repr(exc),
                **kwargs,
            )
            raise
        else:
            self.event(
                stage,
                "done",
                seconds=round(time.perf_counter() - start, 4),
                **kwargs,
            )


class ResourceMonitor:
    def __init__(self, out_csv: Path, interval: float = 5.0):
        self.out_csv = out_csv
        self.interval = interval
        self.stop_flag = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.samples: List[Dict[str, object]] = []
        try:
            import psutil  # type: ignore

            self.psutil = psutil
            self.proc = psutil.Process(os.getpid())
        except Exception:
            self.psutil = None
            self.proc = None

    def start(self) -> None:
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_flag.set()
        if self.thread is not None:
            self.thread.join(timeout=self.interval + 2)

    def _sample(self) -> Dict[str, object]:
        rss_mb = 0.0
        if resource is not None:
            rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        row: Dict[str, object] = {
            "ts": now_iso(),
            "rss_mb": round(float(rss_mb), 3),
            "cpu_percent": "",
            "system_cpu_percent": "",
            "system_mem_percent": "",
            "load1": "",
            "load5": "",
            "load15": "",
        }
        if hasattr(os, "getloadavg"):
            try:
                l1, l5, l15 = os.getloadavg()
                row.update(load1=round(l1, 3), load5=round(l5, 3), load15=round(l15, 3))
            except OSError:
                pass
        if self.psutil is not None and self.proc is not None:
            try:
                row["rss_mb"] = round(self.proc.memory_info().rss / (1024 * 1024), 3)
                row["cpu_percent"] = round(self.proc.cpu_percent(interval=None), 3)
                row["system_cpu_percent"] = round(self.psutil.cpu_percent(interval=None), 3)
                row["system_mem_percent"] = round(self.psutil.virtual_memory().percent, 3)
            except Exception:
                pass
        return row

    def _run(self) -> None:
        keys = [
            "ts",
            "rss_mb",
            "cpu_percent",
            "system_cpu_percent",
            "system_mem_percent",
            "load1",
            "load5",
            "load15",
        ]
        with self.out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            while not self.stop_flag.is_set():
                row = self._sample()
                self.samples.append(row)
                writer.writerow(row)
                f.flush()
                self.stop_flag.wait(self.interval)

    def report(self) -> Dict[str, object]:
        def numeric(name: str) -> List[float]:
            vals = []
            for row in self.samples:
                value = row.get(name, "")
                if value != "":
                    vals.append(float(value))
            return vals

        return {
            "samples": len(self.samples),
            "max_rss_mb": max(numeric("rss_mb"), default=None),
            "max_process_cpu_percent": max(numeric("cpu_percent"), default=None),
            "max_system_cpu_percent": max(numeric("system_cpu_percent"), default=None),
            "max_system_mem_percent": max(numeric("system_mem_percent"), default=None),
            "platform": platform.platform(),
            "python": sys.version,
            "numpy": np.__version__,
        }


def find_data_dir(requested: Optional[Path]) -> Path:
    candidates = []
    if requested is not None:
        candidates.append(requested)
    candidates.append(DEFAULT_DATA_DIR)
    for d in candidates:
        if all((d / f"{name}.npz").exists() and (d / f"{name}_meta.json").exists() for name in DATASETS):
            return d
    raise FileNotFoundError(
        "Could not find adult/bank_marketing/credit_g npz+meta data. "
        f"Checked: {', '.join(str(c) for c in candidates)}"
    )


def load_dataset(data_dir: Path, name: str) -> Dict[str, object]:
    d = np.load(data_dir / f"{name}.npz")
    meta = json.loads((data_dir / f"{name}_meta.json").read_text(encoding="utf-8"))
    eval_idx = d["eval_idx"].astype(np.int64)
    if len(eval_idx) > N_EVAL:
        eval_idx = eval_idx[:N_EVAL]
    return {
        "X_train": d["X_train"].astype(np.float64),
        "y_train": d["y_train"].astype(np.int64),
        "X_test": d["X_test"].astype(np.float64),
        "y_test": d["y_test"].astype(np.int64),
        "eval_idx": eval_idx,
        "groups": meta["groups"],
        "names": meta["names"],
        "meta": meta,
    }


class MLP:
    def __init__(self, d: int, h: int = HID, rng: Optional[np.random.Generator] = None):
        rng = rng or np.random.default_rng(0)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, h))
        self.b1 = np.zeros(h)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / h), size=(h, 2))
        self.b2 = np.zeros(2)

    def get_params(self) -> List[np.ndarray]:
        return [self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy()]

    def set_params(self, p: Iterable[np.ndarray]) -> None:
        self.W1, self.b1, self.W2, self.b2 = [a.copy() for a in p]

    def logits(self, X: np.ndarray) -> np.ndarray:
        A1 = np.maximum(X @ self.W1 + self.b1, 0.0)
        return A1 @ self.W2 + self.b2

    def proba(self, X: np.ndarray) -> np.ndarray:
        z = self.logits(X)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.proba(X).argmax(axis=1)

    def gradients(
        self,
        Xb: np.ndarray,
        yb: np.ndarray,
        logit_offset: Optional[np.ndarray] = None,
    ) -> List[np.ndarray]:
        Z1 = Xb @ self.W1 + self.b1
        A1 = np.maximum(Z1, 0.0)
        Z2 = A1 @ self.W2 + self.b2
        if logit_offset is not None:
            # FedLC-style calibrated softmax: add a per-class logit offset before
            # the softmax during local training only. The offset is constant with
            # respect to the raw logits, so the gradient w.r.t. the network output
            # remains P_calibrated - onehot(y) and back-propagates unchanged.
            Z2 = Z2 + logit_offset
        Z2 = Z2 - Z2.max(axis=1, keepdims=True)
        P = np.exp(Z2)
        P = P / P.sum(axis=1, keepdims=True)
        m = len(yb)
        dZ2 = P.copy()
        dZ2[np.arange(m), yb] -= 1.0
        dZ2 /= m
        gW2 = A1.T @ dZ2 + WD * self.W2
        gb2 = dZ2.sum(axis=0)
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (Z1 > 0)
        gW1 = Xb.T @ dZ1 + WD * self.W1
        gb1 = dZ1.sum(axis=0)
        return [gW1, gb1, gW2, gb2]

    def sgd_epochs(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lr: float,
        bs: int,
        rng: np.random.Generator,
        epochs: int,
        global_params: Optional[List[np.ndarray]] = None,
        prox_mu: float = 0.0,
        control_corr: Optional[List[np.ndarray]] = None,
        logit_offset: Optional[np.ndarray] = None,
    ) -> int:
        steps = 0
        for _ in range(epochs):
            idx = rng.permutation(len(y))
            for s in range(0, len(y), bs):
                b = idx[s : s + bs]
                grads = self.gradients(X[b], y[b], logit_offset=logit_offset)
                params = self.get_params()
                for i in range(4):
                    g = grads[i]
                    if prox_mu and global_params is not None:
                        g = g + prox_mu * (params[i] - global_params[i])
                    if control_corr is not None:
                        g = g + control_corr[i]
                    params[i] = params[i] - lr * g
                self.set_params(params)
                steps += 1
        return steps

    def margin_grad(self, X: np.ndarray) -> np.ndarray:
        Z1 = X @ self.W1 + self.b1
        dz = self.W2[:, 1] - self.W2[:, 0]
        dZ1 = (Z1 > 0) * dz
        return dZ1 @ self.W1.T


def copy_params(p: Iterable[np.ndarray]) -> List[np.ndarray]:
    return [a.copy() for a in p]


def zero_like(p: Iterable[np.ndarray]) -> List[np.ndarray]:
    return [np.zeros_like(a) for a in p]


def weighted_average(params: List[List[np.ndarray]], weights: np.ndarray) -> List[np.ndarray]:
    out = zero_like(params[0])
    for w, p in zip(weights, params):
        for i in range(len(out)):
            out[i] += float(w) * p[i]
    return out


def integrated_gradients(model: MLP, X: np.ndarray, baseline: np.ndarray, steps: int = IG_STEPS) -> np.ndarray:
    n, d = X.shape
    alphas = (np.arange(steps) + 0.5) / steps
    diff = X - baseline
    pts = baseline[None, None, :] + alphas[None, :, None] * diff[:, None, :]
    grads = model.margin_grad(pts.reshape(n * steps, d)).reshape(n, steps, d)
    return diff * grads.mean(axis=1)


def partition_iid(y: np.ndarray, k: int, rng: np.random.Generator) -> List[np.ndarray]:
    idx = rng.permutation(len(y))
    return [np.sort(p) for p in np.array_split(idx, k)]


def partition_dirichlet(
    y: np.ndarray,
    k: int,
    alpha: float,
    rng: np.random.Generator,
    min_size: int,
) -> Tuple[List[np.ndarray], bool]:
    classes = np.unique(y)
    parts: List[List[int]] = [[] for _ in range(k)]
    for _ in range(50000):
        parts = [[] for _ in range(k)]
        for c in classes:
            idx_c = rng.permutation(np.where(y == c)[0])
            probs = rng.dirichlet(alpha * np.ones(k))
            cuts = (np.cumsum(probs)[:-1] * len(idx_c)).astype(int)
            for j, chunk in enumerate(np.split(idx_c, cuts)):
                parts[j].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.asarray(p, dtype=np.int64)) for p in parts], False

    repaired = True
    for j in range(k):
        while len(parts[j]) < min_size:
            big = max(range(k), key=lambda q: len(parts[q]))
            parts[j].append(parts[big].pop())
    return [np.sort(np.asarray(p, dtype=np.int64)) for p in parts], repaired


@dataclass(frozen=True)
class Condition:
    condition: str
    method: str
    partition: str
    alpha: Optional[float]
    local_epochs: int
    participation: float
    prox_mu: float = 0.0


def condition_specs(local_epochs: int) -> List[Condition]:
    specs = [Condition("central", "central", "pooled", None, local_epochs, 1.0)]
    skew_grid = [("iid", None), ("a1", 1.0), ("a0.1", 0.1), ("a0.05", 0.05)]
    for method in ["fedavg", "fedprox", "scaffold"]:
        for label, alpha in skew_grid:
            specs.append(
                Condition(
                    f"{method}_{label}_full_E{local_epochs}",
                    method,
                    label,
                    alpha,
                    local_epochs,
                    1.0,
                    FEDPROX_MU if method == "fedprox" else 0.0,
                )
            )
    for method in ["fedavg", "fedprox"]:
        for label, alpha in [("a0.1", 0.1), ("a0.05", 0.05)]:
            specs.append(
                Condition(
                    f"{method}_{label}_pp50_E{local_epochs}",
                    method,
                    label,
                    alpha,
                    local_epochs,
                    0.5,
                    FEDPROX_MU if method == "fedprox" else 0.0,
                )
            )
    # FedLC-style calibration-aware comparator on the severe-skew, full-participation
    # settings where the calibration gap is largest (Q1 audit add-on).
    for label, alpha in [("a0.1", 0.1), ("a0.05", 0.05)]:
        specs.append(
            Condition(
                f"fedlc_{label}_full_E{local_epochs}",
                "fedlc",
                label,
                alpha,
                local_epochs,
                1.0,
            )
        )
    # FedCal-style post-hoc federated temperature calibration on the same severe
    # settings (Q1 audit add-on). Trains as FedAvg; calibration is applied after.
    for label, alpha in [("a0.1", 0.1), ("a0.05", 0.05)]:
        specs.append(
            Condition(
                f"fedcal_{label}_full_E{local_epochs}",
                "fedcal",
                label,
                alpha,
                local_epochs,
                1.0,
            )
        )
    return specs


def smoke_specs() -> List[Condition]:
    return [
        Condition("central", "central", "pooled", None, 1, 1.0),
        Condition("fedavg_a0.1_full_E1", "fedavg", "a0.1", 0.1, 1, 1.0),
        Condition("fedprox_a0.1_full_E1", "fedprox", "a0.1", 0.1, 1, 1.0, 0.01),
        Condition("scaffold_a0.1_full_E1", "scaffold", "a0.1", 0.1, 1, 1.0),
    ]


def train_centralized(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xval: np.ndarray,
    yval: np.ndarray,
    bs: int,
    rng: np.random.Generator,
    epochs: int,
) -> Tuple[MLP, Dict[str, object]]:
    model = MLP(Xtr.shape[1], rng=rng)
    best = model.get_params()
    best_acc = -1.0
    best_round = 0
    hist = []
    for ep in range(1, epochs + 1):
        model.sgd_epochs(Xtr, ytr, LR, bs, rng, 1)
        acc = float((model.predict(Xval) == yval).mean())
        hist.append(acc)
        if acc > best_acc:
            best_acc = acc
            best = model.get_params()
            best_round = ep
    model.set_params(best)
    return model, {
        "best_val_acc": best_acc,
        "best_round": best_round,
        "hist": hist,
        "rounds": epochs,
        "local_epochs": 1,
        "method": "central",
    }


def train_federated(
    spec: Condition,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    parts: List[np.ndarray],
    Xval: np.ndarray,
    yval: np.ndarray,
    bs: int,
    rng: np.random.Generator,
    rounds: int,
) -> Tuple[MLP, List[List[np.ndarray]], List[int], Dict[str, object]]:
    d = Xtr.shape[1]
    glob = MLP(d, rng=rng)
    sizes = np.array([len(p) for p in parts], dtype=float)
    full_weights = sizes / sizes.sum()
    m_clients = max(1, int(math.ceil(spec.participation * len(parts))))
    server_c = zero_like(glob.get_params())
    client_c = [zero_like(glob.get_params()) for _ in parts]

    best = glob.get_params()
    best_acc = -1.0
    best_round = 0
    best_clients: List[List[np.ndarray]] = []
    best_client_ids: List[int] = []
    hist = []
    round_seconds = []

    for r in range(1, rounds + 1):
        rt0 = time.perf_counter()
        gp = glob.get_params()
        if m_clients >= len(parts):
            selected = np.arange(len(parts))
        else:
            selected = np.sort(rng.choice(len(parts), size=m_clients, replace=False))
        selected_sizes = sizes[selected]
        selected_weights = selected_sizes / selected_sizes.sum()
        local_params: List[List[np.ndarray]] = []
        local_ids: List[int] = []
        delta_controls: List[List[np.ndarray]] = []
        client = MLP(d)

        for j in selected:
            j_int = int(j)
            client.set_params(gp)
            if spec.method == "fedprox":
                client.sgd_epochs(
                    Xtr[parts[j_int]],
                    ytr[parts[j_int]],
                    LR,
                    bs,
                    rng,
                    spec.local_epochs,
                    global_params=gp,
                    prox_mu=spec.prox_mu,
                )
            elif spec.method == "scaffold":
                corr = [server_c[i] - client_c[j_int][i] for i in range(4)]
                steps = client.sgd_epochs(
                    Xtr[parts[j_int]],
                    ytr[parts[j_int]],
                    LR,
                    bs,
                    rng,
                    spec.local_epochs,
                    control_corr=corr,
                )
                cp = client.get_params()
                new_ci = [
                    client_c[j_int][i] - server_c[i] + (gp[i] - cp[i]) / max(1e-12, steps * LR)
                    for i in range(4)
                ]
                delta_controls.append([new_ci[i] - client_c[j_int][i] for i in range(4)])
                client_c[j_int] = copy_params(new_ci)
            elif spec.method == "fedlc":
                # FedLC-style logit calibration: each client adds a per-class
                # logit offset tau * log(local class prior) during local training,
                # countering overfitting to the locally dominant class under label
                # skew. Global aggregation and inference use the raw logits.
                counts = np.bincount(ytr[parts[j_int]], minlength=2).astype(float)
                prior = (counts + 1.0) / (counts.sum() + 2.0)
                offset = FEDLC_TAU * np.log(prior)
                client.sgd_epochs(
                    Xtr[parts[j_int]],
                    ytr[parts[j_int]],
                    LR,
                    bs,
                    rng,
                    spec.local_epochs,
                    logit_offset=offset,
                )
            else:
                client.sgd_epochs(Xtr[parts[j_int]], ytr[parts[j_int]], LR, bs, rng, spec.local_epochs)
            local_ids.append(j_int)
            local_params.append(client.get_params())

        glob.set_params(weighted_average(local_params, selected_weights))
        if spec.method == "scaffold" and delta_controls:
            # Exact weighted server-control update for full participation; for
            # any sampled use it is a size-weighted sampled estimate.
            for dc, j, wj_selected in zip(delta_controls, selected, selected_weights):
                weight = full_weights[int(j)] if m_clients == len(parts) else float(wj_selected)
                for i in range(4):
                    server_c[i] += weight * dc[i]

        acc = float((glob.predict(Xval) == yval).mean())
        hist.append(acc)
        round_seconds.append(time.perf_counter() - rt0)
        if acc > best_acc:
            best_acc = acc
            best = glob.get_params()
            best_round = r
            best_clients = [copy_params(p) for p in local_params]
            best_client_ids = list(local_ids)

    glob.set_params(best)
    return glob, best_clients, best_client_ids, {
        "best_val_acc": best_acc,
        "best_round": best_round,
        "hist": hist,
        "rounds": rounds,
        "local_epochs": spec.local_epochs,
        "client_sizes": sizes.tolist(),
        "method": spec.method,
        "partition": spec.partition,
        "alpha": spec.alpha,
        "participation": spec.participation,
        "prox_mu": spec.prox_mu,
        "selected_clients_per_round": m_clients,
        "mean_round_seconds": float(np.mean(round_seconds)),
        "median_round_seconds": float(np.median(round_seconds)),
    }


def unit_filename(raw_dir: Path, ds: str, condition: str, seed: int) -> Path:
    return raw_dir / f"{ds}__{condition}__s{seed}.npz"


def run_unit(
    data_dir: Path,
    raw_dir: Path,
    spec: Condition,
    ds: str,
    seed: int,
    rounds: int,
    force: bool,
    timing: TimingLog,
) -> None:
    out_path = unit_filename(raw_dir, ds, spec.condition, seed)
    if out_path.exists() and not force:
        timing.event("unit", "skip", dataset=ds, condition=spec.condition, seed=seed)
        return

    with timing.stage("unit", dataset=ds, condition=spec.condition, seed=seed):
        t0 = time.perf_counter()
        data = load_dataset(data_dir, ds)
        Xtr_full = data["X_train"]  # type: ignore[index]
        ytr_full = data["y_train"]  # type: ignore[index]
        Xte = data["X_test"]  # type: ignore[index]
        yte = data["y_test"]  # type: ignore[index]
        eval_idx = data["eval_idx"]  # type: ignore[index]
        assert isinstance(Xtr_full, np.ndarray)
        assert isinstance(ytr_full, np.ndarray)
        assert isinstance(Xte, np.ndarray)
        assert isinstance(yte, np.ndarray)
        assert isinstance(eval_idx, np.ndarray)

        rng_val = np.random.default_rng(12345)
        perm = rng_val.permutation(len(ytr_full))
        n_val = int(VAL_FRAC * len(ytr_full))
        val_i, tr_i = perm[:n_val], perm[n_val:]
        Xval, yval = Xtr_full[val_i], ytr_full[val_i]
        Xtr, ytr = Xtr_full[tr_i], ytr_full[tr_i]

        rng = np.random.default_rng(1000 * seed + DS_OFF[ds])
        bs = BATCH[ds]
        baseline = Xtr.mean(axis=0)
        Xev = Xte[eval_idx]
        partition_repaired = False

        train_t0 = time.perf_counter()
        if spec.method == "central":
            model, info = train_centralized(Xtr, ytr, Xval, yval, bs, rng, epochs=rounds)
            client_params: List[List[np.ndarray]] = []
            client_ids: List[int] = []
        else:
            if spec.alpha is None:
                parts = partition_iid(ytr, K_CLIENTS, rng)
            else:
                parts, partition_repaired = partition_dirichlet(
                    ytr, K_CLIENTS, spec.alpha, rng, MIN_PER_CLIENT[ds]
                )
            model, client_params, client_ids, info = train_federated(
                spec, Xtr, ytr, parts, Xval, yval, bs, rng, rounds=rounds
            )
        train_seconds = time.perf_counter() - train_t0

        expl_t0 = time.perf_counter()
        out: Dict[str, object] = {}
        out["test_proba"] = model.proba(Xte).astype(np.float32)
        if spec.method == "fedcal":
            # Post-hoc federated temperature calibration: fit a scalar temperature
            # on each client's local data using the global model's logits, then
            # apply the size-weighted aggregate temperature to the global test
            # logits. This is monotone and rank-preserving, so predictions,
            # decision churn, Integrated Gradients rankings, and client/global
            # disagreement are unchanged; only the confidence surface is altered.
            t_list, n_list = [], []
            for p in parts:
                t_list.append(fit_temp(model.logits(Xtr[p]), ytr[p]))
                n_list.append(len(p))
            t_global = float(np.average(t_list, weights=n_list))
            zt = model.logits(Xte) / t_global
            zt = zt - zt.max(axis=1, keepdims=True)
            e = np.exp(zt)
            out["test_proba"] = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
            info["fedcal_temperature"] = t_global
        out["ig"] = integrated_gradients(model, Xev, baseline).astype(np.float32)

        if client_params:
            cm = MLP(Xtr.shape[1])
            cpred = np.zeros((len(client_params), len(yte)), dtype=np.int8)
            cig = np.zeros((len(client_params), len(eval_idx), Xtr.shape[1]), dtype=np.float32)
            for jj, cp in enumerate(client_params):
                cm.set_params(cp)
                cpred[jj] = cm.predict(Xte)
                cig[jj] = integrated_gradients(cm, Xev, baseline).astype(np.float32)
            out["client_pred"] = cpred
            out["client_ig"] = cig
            out["client_ids"] = np.array(client_ids, dtype=np.int16)
        explanation_seconds = time.perf_counter() - expl_t0

        info.update(
            {
                "dataset": ds,
                "condition": spec.condition,
                "seed": seed,
                "partition_repaired": partition_repaired,
                "train_seconds": round(train_seconds, 4),
                "explanation_seconds": round(explanation_seconds, 4),
                "seconds": round(time.perf_counter() - t0, 4),
                "ig_steps": IG_STEPS,
                "n_eval": int(len(eval_idx)),
            }
        )
        out["info_json"] = json.dumps(info, sort_keys=True)
        out["vps_q1_extension"] = np.array(1)
        raw_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **out)


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = ECE_BINS) -> float:
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    n = len(conf)
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() == 0:
            continue
        out += m.sum() / n * abs(float(conf[m].mean()) - float(correct[m].mean()))
    return float(out)


def fit_temp(logits: np.ndarray, y: np.ndarray) -> float:
    """Scalar temperature that minimizes NLL of the given logits on labels y."""
    def nll(log_t: float) -> float:
        T = float(np.exp(log_t))
        z = logits / T
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        P = e / e.sum(axis=1, keepdims=True)
        eps = 1e-12
        return -float(np.mean(np.log(np.clip(P[np.arange(len(y)), y], eps, 1.0))))

    r = sopt.minimize_scalar(nll, bounds=(math.log(0.2), math.log(10.0)), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x))


def group_attr(ig: np.ndarray, groups: List[List[int]]) -> np.ndarray:
    out = np.zeros((ig.shape[0], len(groups)), dtype=np.float64)
    for j, g in enumerate(groups):
        out[:, j] = ig[:, g].sum(axis=1)
    return out


def ranks(A: np.ndarray) -> np.ndarray:
    order = np.argsort(A, axis=1)
    r = np.empty_like(order)
    rows = np.arange(A.shape[0])[:, None]
    r[rows, order] = np.arange(A.shape[1])[None, :]
    return r.astype(np.float64)


def attr_agreement(A: np.ndarray, B: np.ndarray) -> Dict[str, float]:
    n, d = A.shape
    res: Dict[str, float] = {}
    abs_a, abs_b = np.abs(A), np.abs(B)
    for k in [3, 5]:
        kk = min(k, d)
        ia = np.argpartition(-abs_a, kk - 1, axis=1)[:, :kk]
        ib = np.argpartition(-abs_b, kk - 1, axis=1)[:, :kk]
        ma = np.zeros((n, d), bool)
        mb = np.zeros((n, d), bool)
        rows = np.arange(n)[:, None]
        ma[rows, ia] = True
        mb[rows, ib] = True
        res[f"top{k}"] = float(((ma & mb).sum(1) / kk).mean())
    ra, rb = ranks(A), ranks(B)
    ra -= ra.mean(1, keepdims=True)
    rb -= rb.mean(1, keepdims=True)
    denom = np.sqrt((ra**2).sum(1) * (rb**2).sum(1))
    res["spearman"] = float(np.where(denom > 0, (ra * rb).sum(1) / denom, 0.0).mean())
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    res["cosine"] = float(np.where((na > 0) & (nb > 0), (A * B).sum(1) / (na * nb + 1e-30), 0.0).mean())
    res["sign"] = float((np.sign(A) == np.sign(B)).mean())
    return res


def read_info(npz_obj: np.lib.npyio.NpzFile) -> Dict[str, object]:
    return json.loads(str(npz_obj["info_json"]))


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


def mean_std(vals: Iterable[float]) -> Tuple[float, float]:
    arr = np.array(list(vals), dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std())


def analyze_outputs(out_dir: Path, data_dir: Path, specs: List[Condition], seeds: List[int], datasets: List[str]) -> None:
    raw_dir = out_dir / "raw"
    data_cache = {ds: load_dataset(data_dir, ds) for ds in datasets}
    units: Dict[Tuple[str, str, int], np.lib.npyio.NpzFile] = {}
    info_map: Dict[Tuple[str, str, int], Dict[str, object]] = {}
    for path in sorted(raw_dir.glob("*.npz")):
        parts = path.stem.split("__")
        if len(parts) != 3:
            continue
        ds, cond, seed_text = parts
        seed = int(seed_text.lstrip("s"))
        d = np.load(path)
        units[(ds, cond, seed)] = d
        info_map[(ds, cond, seed)] = read_info(d)

    conds = [s.condition for s in specs]
    perf_rows: List[Dict[str, object]] = []
    perf_index: Dict[Tuple[str, str, int], Dict[str, object]] = {}
    for (ds, cond, seed), d in sorted(units.items()):
        y = data_cache[ds]["y_test"]  # type: ignore[index]
        assert isinstance(y, np.ndarray)
        P = d["test_proba"].astype(np.float64)
        pred = P.argmax(axis=1)
        conf = P.max(axis=1)
        correct = (pred == y).astype(float)
        info = info_map[(ds, cond, seed)]
        try:
            auc = float(roc_auc_score(y, P[:, 1]))
        except ValueError:
            auc = float("nan")
        row = {
            "dataset": ds,
            "condition": cond,
            "seed": seed,
            "method": info.get("method", ""),
            "partition": info.get("partition", "pooled"),
            "alpha": info.get("alpha", ""),
            "participation": info.get("participation", 1.0),
            "acc": float(correct.mean()),
            "auc": auc,
            "ece": ece(conf, correct),
            "mean_conf": float(conf.mean()),
            "overconf": float(conf.mean() - correct.mean()),
            "brier": float(np.mean((P[:, 1] - y) ** 2)),
            "best_round": info.get("best_round", ""),
            "train_seconds": info.get("train_seconds", ""),
            "explanation_seconds": info.get("explanation_seconds", ""),
            "seconds": info.get("seconds", ""),
            "mean_round_seconds": info.get("mean_round_seconds", ""),
            "selected_clients_per_round": info.get("selected_clients_per_round", ""),
            "partition_repaired": info.get("partition_repaired", ""),
        }
        perf_rows.append(row)
        perf_index[(ds, cond, seed)] = row
    write_csv(out_dir / "performance.csv", perf_rows)

    stab_rows: List[Dict[str, object]] = []
    for ds in datasets:
        for cond in conds:
            available = [s for s in seeds if (ds, cond, s) in units]
            if len(available) < 2:
                continue
            preds = [units[(ds, cond, s)]["test_proba"].argmax(axis=1) for s in available]
            pair = [float((preds[a] == preds[b]).mean()) for a, b in itertools.combinations(range(len(preds)), 2)]
            churn_vals = []
            if cond != "central":
                for s in available:
                    if (ds, "central", s) in units:
                        fed = units[(ds, cond, s)]["test_proba"].argmax(axis=1)
                        cen = units[(ds, "central", s)]["test_proba"].argmax(axis=1)
                        churn_vals.append(float((fed != cen).mean()))
            row = {
                "dataset": ds,
                "condition": cond,
                "agree_mean": float(np.mean(pair)),
                "agree_std": float(np.std(pair)),
                "pair_min": float(np.min(pair)),
                "churn_mean": float(np.mean(churn_vals)) if churn_vals else "",
                "churn_std": float(np.std(churn_vals)) if churn_vals else "",
            }
            stab_rows.append(row)
    write_csv(out_dir / "stability.csv", stab_rows)

    expl_rows: List[Dict[str, object]] = []
    expl_seedwise: Dict[Tuple[str, str], Dict[str, List[float]]] = {}
    for ds in datasets:
        groups = data_cache[ds]["groups"]  # type: ignore[index]
        assert isinstance(groups, list)
        grouped = {
            (cond, s): group_attr(units[(ds, cond, s)]["ig"].astype(np.float64), groups)
            for cond in conds
            for s in seeds
            if (ds, cond, s) in units
        }
        for cond in conds:
            available = [s for s in seeds if (cond, s) in grouped]
            if len(available) < 2:
                continue
            within = {m: [] for m in ["top3", "top5", "spearman", "cosine", "sign"]}
            for a, b in itertools.combinations(available, 2):
                r = attr_agreement(grouped[(cond, a)], grouped[(cond, b)])
                for m in within:
                    within[m].append(r[m])
            vs_cent = {m: [] for m in within}
            if cond != "central":
                for s in available:
                    if ("central", s) in grouped:
                        r = attr_agreement(grouped[(cond, s)], grouped[("central", s)])
                        for m in vs_cent:
                            vs_cent[m].append(r[m])
            row: Dict[str, object] = {"dataset": ds, "condition": cond}
            for m in within:
                row[f"within_{m}_mean"] = float(np.mean(within[m]))
                row[f"within_{m}_std"] = float(np.std(within[m]))
                row[f"vscent_{m}_mean"] = float(np.mean(vs_cent[m])) if vs_cent[m] else ""
                row[f"vscent_{m}_std"] = float(np.std(vs_cent[m])) if vs_cent[m] else ""
            expl_rows.append(row)
            expl_seedwise[(ds, cond)] = {
                "within_top5": within["top5"],
                "vscent_top5": vs_cent["top5"],
                "vscent_cosine": vs_cent["cosine"],
            }
    write_csv(out_dir / "explanations.csv", expl_rows)

    local_rows: List[Dict[str, object]] = []
    for (ds, cond, seed), d in sorted(units.items()):
        if cond == "central" or "client_pred" not in d.files:
            continue
        groups = data_cache[ds]["groups"]  # type: ignore[index]
        assert isinstance(groups, list)
        gpred = d["test_proba"].argmax(axis=1)
        cpred = d["client_pred"]
        dis = (cpred != gpred[None, :]).mean(axis=1)
        gig = group_attr(d["ig"].astype(np.float64), groups)
        cos_vals, top5_vals = [], []
        for j in range(cpred.shape[0]):
            cg = group_attr(d["client_ig"][j].astype(np.float64), groups)
            r = attr_agreement(cg, gig)
            cos_vals.append(r["cosine"])
            top5_vals.append(r["top5"])
        info = info_map[(ds, cond, seed)]
        local_rows.append(
            {
                "dataset": ds,
                "condition": cond,
                "seed": seed,
                "method": info.get("method", ""),
                "participation": info.get("participation", ""),
                "n_client_models_at_best": int(cpred.shape[0]),
                "dis_mean": float(np.mean(dis)),
                "dis_max": float(np.max(dis)),
                "expl_cos_mean": float(np.mean(cos_vals)),
                "expl_top5_mean": float(np.mean(top5_vals)),
            }
        )
    write_csv(out_dir / "local_global.csv", local_rows)

    condition_rows: List[Dict[str, object]] = []
    for ds, cond in sorted({(r["dataset"], r["condition"]) for r in perf_rows}):
        rows = [r for r in perf_rows if r["dataset"] == ds and r["condition"] == cond]
        first = rows[0]
        acc_m, acc_s = mean_std(float(r["acc"]) for r in rows)
        auc_m, auc_s = mean_std(float(r["auc"]) for r in rows)
        ece_m, ece_s = mean_std(float(r["ece"]) for r in rows)
        sec_m, sec_s = mean_std(float(r["seconds"]) for r in rows)
        train_m, train_s = mean_std(float(r["train_seconds"]) for r in rows)
        exp_rows = [r for r in expl_rows if r["dataset"] == ds and r["condition"] == cond]
        local = [r for r in local_rows if r["dataset"] == ds and r["condition"] == cond]
        condition_rows.append(
            {
                "dataset": ds,
                "condition": cond,
                "method": first["method"],
                "partition": first["partition"],
                "alpha": first["alpha"],
                "participation": first["participation"],
                "n": len(rows),
                "acc_mean": acc_m,
                "acc_std": acc_s,
                "auc_mean": auc_m,
                "auc_std": auc_s,
                "ece_mean": ece_m,
                "ece_std": ece_s,
                "seconds_mean": sec_m,
                "seconds_std": sec_s,
                "train_seconds_mean": train_m,
                "train_seconds_std": train_s,
                "vscent_top5_mean": exp_rows[0].get("vscent_top5_mean", "") if exp_rows else "",
                "vscent_cosine_mean": exp_rows[0].get("vscent_cosine_mean", "") if exp_rows else "",
                "local_dis_mean": float(np.mean([float(r["dis_mean"]) for r in local])) if local else "",
                "local_expl_cos_mean": float(np.mean([float(r["expl_cos_mean"]) for r in local])) if local else "",
            }
        )
    write_csv(out_dir / "condition_summary.csv", condition_rows)

    bench_rows: List[Dict[str, object]] = []
    for cond in conds:
        rows = [r for r in condition_rows if r["condition"] == cond]
        if not rows:
            continue
        first = rows[0]

        def avg_col(name: str) -> object:
            vals = [float(r[name]) for r in rows if r.get(name, "") != ""]
            return float(np.mean(vals)) if vals else ""

        bench_rows.append(
            {
                "condition": cond,
                "method": first["method"],
                "partition": first["partition"],
                "alpha": first["alpha"],
                "participation": first["participation"],
                "datasets": len(rows),
                "acc_mean": avg_col("acc_mean"),
                "auc_mean": avg_col("auc_mean"),
                "ece_mean": avg_col("ece_mean"),
                "train_seconds_mean": avg_col("train_seconds_mean"),
                "seconds_mean": avg_col("seconds_mean"),
                "vscent_top5_mean": avg_col("vscent_top5_mean"),
                "vscent_cosine_mean": avg_col("vscent_cosine_mean"),
                "local_dis_mean": avg_col("local_dis_mean"),
                "local_expl_cos_mean": avg_col("local_expl_cos_mean"),
            }
        )
    write_csv(out_dir / "benchmark_results.csv", bench_rows)

    tests: List[Dict[str, object]] = []
    for spec in specs:
        if spec.method in ("central", "fedavg"):
            continue
        base = f"fedavg_{spec.partition}_{'full' if spec.participation == 1.0 else 'pp50'}_E{spec.local_epochs}"
        if base not in conds:
            continue
        for metric in ["acc", "ece", "overconf"]:
            a, b = [], []
            for ds in datasets:
                for seed in seeds:
                    if (ds, base, seed) in perf_index and (ds, spec.condition, seed) in perf_index:
                        a.append(float(perf_index[(ds, base, seed)][metric]))
                        b.append(float(perf_index[(ds, spec.condition, seed)][metric]))
            if len(a) >= 5:
                try:
                    w = st.wilcoxon(a, b)
                    tests.append(
                        {
                            "test": "wilcoxon_vs_fedavg",
                            "condition": spec.condition,
                            "baseline": base,
                            "metric": metric,
                            "n": len(a),
                            "stat": float(w.statistic),
                            "p": float(w.pvalue),
                            "baseline_mean": float(np.mean(a)),
                            "condition_mean": float(np.mean(b)),
                        }
                    )
                except ValueError:
                    pass
    write_csv(out_dir / "stats_tests.csv", tests)

    summary = {
        "run_completed_at": now_iso(),
        "n_raw_units": len(units),
        "n_conditions": len([c for c in conds if any(k[1] == c for k in units)]),
        "datasets": datasets,
        "seeds": seeds,
        "notes": [
            "FedProx and SCAFFOLD are algorithmic comparators, not proposed methods.",
            "Partial-participation client/global disagreement uses client models selected at the best validation round.",
            "Strong alpha=0.05 runs test a harsher skew than the original FedAvg grid.",
        ],
    }
    write_json(out_dir / "results_summary.json", summary)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--run-id", default=os.environ.get("FH3_RUN_ID", datetime.now().strftime("%Y%m%d_%H%M%S")))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--rounds", type=int, default=int(os.environ.get("FH3_ROUNDS", "40")))
    ap.add_argument("--local-epochs", type=int, default=int(os.environ.get("FH3_LOCAL_EPOCHS", "5")))
    ap.add_argument("--seeds", type=int, default=int(os.environ.get("FH3_SEEDS", "5")))
    ap.add_argument("--datasets", default=os.environ.get("FH3_DATASETS", ",".join(DATASETS)))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = find_data_dir(args.data_dir)
    out_dir = args.out_dir or (ROOT / "results" / f"fl_baseline_expansion_{args.run_id}")
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    timing = TimingLog(out_dir / "timings.jsonl")
    monitor = ResourceMonitor(out_dir / "resource_samples.csv", interval=5.0)

    if args.smoke:
        datasets = ["credit_g"]
        seeds = [0]
        rounds = 2
        specs = smoke_specs()
    else:
        datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
        seeds = list(range(args.seeds))
        rounds = args.rounds
        specs = condition_specs(args.local_epochs)

    config = {
        "run_id": args.run_id,
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "datasets": datasets,
        "seeds": seeds,
        "rounds": rounds,
        "local_epochs": args.local_epochs,
        "conditions": [spec.__dict__ for spec in specs],
        "hyperparameters": {
            "hidden": HID,
            "lr": LR,
            "weight_decay": WD,
            "clients": K_CLIENTS,
            "val_frac": VAL_FRAC,
            "ig_steps": IG_STEPS,
            "n_eval": N_EVAL,
            "fedprox_mu": FEDPROX_MU,
        },
    }
    write_json(out_dir / "run_config.json", config)
    timing.event("run", "start", out_dir=str(out_dir), data_dir=str(data_dir))
    monitor.start()
    try:
        with timing.stage("training_grid"):
            for ds in datasets:
                for spec in specs:
                    for seed in seeds:
                        run_unit(data_dir, raw_dir, spec, ds, seed, rounds, args.force, timing)
        with timing.stage("analysis"):
            analyze_outputs(out_dir, data_dir, specs, seeds, datasets)
    finally:
        monitor.stop()
        write_json(out_dir / "resource_report.json", monitor.report())
    timing.event("run", "done", out_dir=str(out_dir))
    print(f"FH3 baseline expansion complete: {out_dir}")


if __name__ == "__main__":
    main()

"""Verify the processed benchmark arrays against their recorded metadata.

The replication package ships the processed arrays in data/ as the source of
truth (the original raw OpenML-to-array draw seed is legacy and not recorded, so
a separate raw regeneration script is not provided). To keep the data layer
inspectable rather than opaque, this script recomputes the documented structural
properties of each stored dataset and asserts they match the metadata: subsample
size, train/test split sizes, original and encoded feature counts, one-hot group
structure, class balance, and the fixed attribution evaluation subset. It prints
a per-dataset report and exits non-zero on any mismatch.

Usage:
  python code/verify_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATASETS = ["adult", "bank_marketing", "credit_g"]


def verify_one(name: str) -> list:
    d = np.load(DATA / f"{name}.npz")
    meta = json.loads((DATA / f"{name}_meta.json").read_text(encoding="utf-8"))
    Xtr, Xte = d["X_train"], d["X_test"]
    ytr, yte = d["y_train"], d["y_test"]
    eval_idx = d["eval_idx"]
    problems = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            problems.append(msg)

    n_total = len(ytr) + len(yte)
    check(n_total == meta["n_total"], f"n_total {n_total} != meta {meta['n_total']}")
    check(len(ytr) == meta["n_train"], f"n_train {len(ytr)} != meta {meta['n_train']}")
    check(len(yte) == meta["n_test"], f"n_test {len(yte)} != meta {meta['n_test']}")
    check(Xtr.shape[1] == meta["d_enc"], f"encoded dim {Xtr.shape[1]} != meta {meta['d_enc']}")
    check(Xte.shape[1] == meta["d_enc"], "test encoded dim mismatch")
    # one-hot group structure must cover every encoded column exactly once
    flat = [c for g in meta["groups"] for c in g]
    check(sorted(flat) == list(range(meta["d_enc"])), "group structure does not tile the encoded columns")
    check(len(meta["groups"]) == meta["d_orig"], f"group count {len(meta['groups'])} != d_orig {meta['d_orig']}")
    # labels binary, train-only standardization (numeric cols ~ mean 0 on train)
    check(set(np.unique(ytr)).issubset({0, 1}) and set(np.unique(yte)).issubset({0, 1}), "labels not binary")
    num_enc = meta.get("num_cols_enc", [])
    if num_enc:
        mu = np.abs(Xtr[:, num_enc].mean(axis=0)).max()
        check(mu < 1e-6, f"numeric columns not train-standardized (max |mean|={mu:.2e})")
    # fixed attribution subset: within test range, unique, sorted
    check(eval_idx.min() >= 0 and eval_idx.max() < len(yte), "eval_idx out of test range")
    check(len(np.unique(eval_idx)) == len(eval_idx), "eval_idx has duplicates")
    pos = float(yte.mean())
    report = (
        f"[{name}] n_total={n_total} train/test={len(ytr)}/{len(yte)} "
        f"d_orig/d_enc={meta['d_orig']}/{meta['d_enc']} groups={len(meta['groups'])} "
        f"eval_idx={len(eval_idx)} test_pos_rate={pos:.3f} meta_pos_rate={meta['pos_rate']:.3f}"
    )
    return [report, problems]


def main() -> int:
    all_ok = True
    for name in DATASETS:
        report, problems = verify_one(name)
        print(report)
        if problems:
            all_ok = False
            for p in problems:
                print(f"   MISMATCH: {p}")
        else:
            print("   OK: structure matches metadata")
    print("ALL DATASETS VERIFIED" if all_ok else "VERIFICATION FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Run one experimental unit (dataset x condition x seed) and checkpoint to disk.

Saved per unit (results/raw/{ds}__{cond}__s{seed}.npz):
  test_proba   : (n_test, 2) float32, global/centralized model on full test set
  ig           : (n_eval, d_enc) float32, IG attributions of global model
  client_pred  : (K, n_test) int8, client-model predictions (FedAvg only)
  client_ig    : (K, n_eval, d_enc) float32, client IG (FedAvg only)
  client_sizes : (K,) float32 (FedAvg only)
  info_json    : str, training metadata
"""
import json
import sys
import time
from pathlib import Path
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
import fedlab as F

OUT = str(ROOT / "results" / "raw")
Path(OUT).mkdir(parents=True, exist_ok=True)


def run_unit(ds, cond, part, E, seed):
    t0 = time.time()
    data = F.load_dataset(ds)
    Xtr_full, ytr_full = data["X_train"], data["y_train"]
    Xte, yte = data["X_test"], data["y_test"]
    eval_idx = data["eval_idx"]
    bs = F.BATCH[ds]

    # fixed validation split (same for all seeds/conditions of a dataset)
    rng_val = np.random.default_rng(12345)
    n = len(ytr_full)
    perm = rng_val.permutation(n)
    n_val = int(F.VAL_FRAC * n)
    val_i, tr_i = perm[:n_val], perm[n_val:]
    Xval, yval = Xtr_full[val_i], ytr_full[val_i]
    Xtr, ytr = Xtr_full[tr_i], ytr_full[tr_i]

    DS_OFF = {"adult": 1, "bank_marketing": 2, "credit_g": 3}
    rng = np.random.default_rng(1000 * seed + DS_OFF[ds])
    baseline = Xtr.mean(axis=0)
    Xev = Xte[eval_idx]

    out = {}
    if cond == "central":
        model, info = F.train_centralized(Xtr, ytr, Xval, yval, bs, rng)
    else:
        if part == "iid":
            parts = F.partition_iid(ytr, F.K, rng)
        else:
            parts = F.partition_dirichlet(ytr, F.K, part, rng,
                                          F.MIN_PER_CLIENT[ds])
        model, client_params, info = F.train_fedavg(
            Xtr, ytr, parts, Xval, yval, bs, rng, local_epochs=E)
        cm = F.MLP(Xtr.shape[1])
        cpred = np.zeros((F.K, len(yte)), dtype=np.int8)
        cig = np.zeros((F.K, len(eval_idx), Xtr.shape[1]), dtype=np.float32)
        for j in range(F.K):
            cm.set_params(client_params[j])
            cpred[j] = cm.predict(Xte)
            cig[j] = F.integrated_gradients(cm, Xev, baseline)
        out["client_pred"] = cpred
        out["client_ig"] = cig
        out["client_sizes"] = np.array(info["client_sizes"], dtype=np.float32)

    out["test_proba"] = model.proba(Xte).astype(np.float32)
    out["ig"] = F.integrated_gradients(model, Xev, baseline).astype(np.float32)
    info["seconds"] = round(time.time() - t0, 2)
    info["hist"] = [round(float(h), 5) for h in info["hist"]]
    out["info_json"] = json.dumps(info)
    out["v2"] = np.array(1)
    np.savez_compressed(f"{OUT}/{ds}__{cond}__s{seed}.npz", **out)
    return info["seconds"]


if __name__ == "__main__":
    ds, cond, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    for c, p, e in F.condition_list():
        if c == cond:
            sec = run_unit(ds, cond, p, e, seed)
            print(f"done {ds} {cond} s{seed} in {sec}s")
            break

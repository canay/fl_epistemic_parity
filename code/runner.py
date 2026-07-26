"""Time-budgeted resumable runner. Usage: runner.py SHARD NSHARDS [MAX_SEC]."""
import os
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
import fedlab as F
from run_unit import run_unit, OUT

shard = int(sys.argv[1]) if len(sys.argv) > 1 else 0
nsh = int(sys.argv[2]) if len(sys.argv) > 2 else 1
max_sec = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0

t0 = time.time()
units = F.unit_list()
def _done(u):
    p = f"{OUT}/{u[0]}__{u[1]}__s{u[4]}.npz"
    if not os.path.exists(p):
        return False
    try:
        import numpy as _np
        return "v2" in _np.load(p).files
    except Exception:
        return False

pending = [(i, u) for i, u in enumerate(units) if not _done(u)]
mine = [u for i, u in pending if i % nsh == shard]
done = 0
for ds, cond, part, E, seed in mine:
    if time.time() - t0 > max_sec:
        break
    try:
        sec = run_unit(ds, cond, part, E, seed)
        done += 1
        print(f"[shard {shard}] {ds} {cond} s{seed}: {sec}s", flush=True)
    except RuntimeError as e:
        print(f"[shard {shard}] SKIP {ds} {cond} s{seed}: {e}", flush=True)
remaining = len(mine) - done
print(f"[shard {shard}] finished {done}, remaining {remaining}", flush=True)

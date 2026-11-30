"""Check prediction files of one date: present for every step, y_pred finite, member count. Prints one line per file."""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

pred_dir, date, steps, n_members = Path(sys.argv[1]), sys.argv[2], [int(s) for s in sys.argv[3].split(",")], int(sys.argv[4])
bad = 0
for s in steps:
    p = pred_dir / f"predictions_{date}_step{s:03d}.nc"
    if not p.exists():
        print(f"[check] MISSING {p}"); bad += 1; continue
    with xr.open_dataset(p) as ds:
        y = ds["y_pred"].values
        mdim = [d for d in ds["y_pred"].dims if "ens" in d or "member" in d]
        nm = ds["y_pred"].sizes[mdim[0]] if mdim else -1
        nonfinite = int((~np.isfinite(y)).sum())
        ok = nonfinite == 0 and nm == n_members
        bad += 0 if ok else 1
        print(f"[check] {'OK' if ok else 'BAD'} {p.name} dims={dict(ds['y_pred'].sizes)} members={nm} nonfinite={nonfinite}")
print(f"[check] files_bad={bad}")
sys.exit(1 if bad else 0)

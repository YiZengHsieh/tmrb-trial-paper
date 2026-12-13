"""Download the PhysioNet Multimodal Gait Dataset (EMG + force plates) and align them.

EMG files hold 12 bilateral lower-limb MAV envelopes (~16 Hz). Force-plate files hold bilateral
GRF/moments, assumed sampled at 1000 Hz and starting synchronously with the EMG stream.
We low-pass the vertical GRFs (10 Hz), normalise them by body weight and resample them on the
EMG time stamps.
Usage: python scripts/extract_gait.py --subjects 1-30 --out data/gait
"""
import argparse
import io
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

BASE = "https://physionet-open.s3.amazonaws.com/multimodal-gait-dataset/1.0.0/Dataset"
FS_FP = 1000.0


def get(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if attempt == 4 or "404" in str(e) or "403" in str(e):
                return None
            print("retry", url, e, file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-30")
    ap.add_argument("--out", default="data/gait")
    a = ap.parse_args()
    lo, hi = map(int, a.subjects.split("-"))
    os.makedirs(a.out, exist_ok=True)
    info = pd.read_csv(io.BytesIO(get(f"{BASE}/subject-info.csv")))
    info.to_csv(os.path.join(a.out, "subject-info.csv"), index=False)
    sos = butter(4, 10, fs=FS_FP, output="sos")
    for s in range(lo, hi + 1):
        outf = os.path.join(a.out, f"S{s}.npz")
        if os.path.exists(outf):
            continue
        row = info[info.Subject == f"S{s}"]
        if row.empty:
            continue
        mass = float(row["WEIGHT(kg)"].iloc[0])
        rec = {}
        for sp in ["0.5", "0.75", "1"]:
            e = get(f"{BASE}/EMG_Data/EMG_S{s}_{sp}.csv")
            f = get(f"{BASE}/FP_Data/FP_S{s}_{sp}.csv")
            if e is None or f is None:
                continue
            emg = pd.read_csv(io.BytesIO(e)).values
            df = pd.read_csv(io.BytesIO(f))
            fzc = [c for c in df.columns if c.strip().endswith("Fz")]
            if len(fzc) != 2:
                print("skip", s, sp, list(df.columns)[:6], file=sys.stderr)
                continue
            fp = df[fzc].values.astype(float)
            t = emg[:, 0]
            tf = np.arange(len(fp)) / FS_FP
            fz = sosfiltfilt(sos, fp, axis=0) / (mass * 9.81)
            m = t <= tf[-1]
            grf = np.stack([np.interp(t[m], tf, fz[:, k]) for k in range(2)], 1)
            rec[f"emg_{sp}"] = emg[m, 1:].astype(np.float32)
            rec[f"grf_{sp}"] = grf.astype(np.float32)
            rec[f"t_{sp}"] = t[m].astype(np.float32)
            rec[f"dur_{sp}"] = np.array([t[-1], tf[-1]])
        if rec:
            np.savez_compressed(outf, mass=mass, **rec)
            print("saved", outf, {k: v.shape for k, v in rec.items() if k.startswith("emg")}, flush=True)


if __name__ == "__main__":
    main()

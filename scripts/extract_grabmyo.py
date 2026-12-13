"""Download GRABMyo (PhysioNet grabmyo 1.1.0) forearm sEMG and reduce each trial to window statistics.

For participants P, sessions 1-3, gestures 1-17 and trials 1-7, the 16 forearm channels (F1..F16)
are band-pass filtered (20-500 Hz) and cut into 200-ms windows with a 100-ms hop.
Per window we store the 16x16 covariance and Hudgins time-domain features (MAV, WL, ZC, SSC).
Usage: python scripts/extract_grabmyo.py --participants 1-10 --out data/grabmyo
"""
import argparse
import io
import os
import sys
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings("ignore")
import wfdb  # noqa: E402

BASE = "https://physionet-open.s3.amazonaws.com/grabmyo/1.1.0"
FS, WIN, HOP = 2048, 410, 205
SOS = butter(4, [20, 500], btype="band", fs=FS, output="sos")


def get(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if attempt == 4:
                raise
            print("retry", url, e, file=sys.stderr)


def td_features(w, thr):
    mav = np.abs(w).mean(0)
    wl = np.abs(np.diff(w, axis=0)).sum(0)
    zc = ((w[:-1] * w[1:] < 0) & (np.abs(w[:-1] - w[1:]) > thr)).sum(0)
    d1, d2 = w[1:-1] - w[:-2], w[1:-1] - w[2:]
    ssc = ((d1 * d2) > thr ** 2).sum(0)
    return np.concatenate([mav, wl, zc, ssc]).astype(np.float32)


def one(args):
    out, s, p, g, t = args
    stem = f"session{s}_participant{p}_gesture{g}_trial{t}"
    d = os.path.join(out, "tmp", stem)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    for ext in ["hea", "dat"]:
        with open(f"{d}.{ext}", "wb") as fh:
            fh.write(get(f"{BASE}/Session{s}/session{s}_participant{p}/{stem}.{ext}"))
    r = wfdb.rdrecord(d)
    names = r.sig_name
    fidx = [names.index(f"F{k}") for k in range(1, 17)]
    x = sosfiltfilt(SOS, r.p_signal[:, fidx], axis=0)
    os.remove(f"{d}.hea")
    os.remove(f"{d}.dat")
    thr = 0.01 * np.std(x)
    covs, feats = [], []
    for st in range(0, x.shape[0] - WIN + 1, HOP):
        w = x[st:st + WIN]
        wc = w - w.mean(0)
        covs.append((wc.T @ wc / WIN).astype(np.float32))
        feats.append(td_features(w, thr))
    raw = x[:2048 * 2].astype(np.float32) if (p == 1 and t == 1) else None
    return s, p, g, t, np.stack(covs), np.stack(feats), raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", default="1-10")
    ap.add_argument("--out", default="data/grabmyo")
    a = ap.parse_args()
    lo, hi = map(int, a.participants.split("-"))
    os.makedirs(a.out, exist_ok=True)
    for p in range(lo, hi + 1):
        outf = os.path.join(a.out, f"participant{p:02d}.npz")
        if os.path.exists(outf):
            continue
        jobs = [(a.out, s, p, g, t) for s in (1, 2, 3) for g in range(1, 18) for t in range(1, 8)]
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(one, jobs))
        cov = np.concatenate([r[4] for r in res])
        feat = np.concatenate([r[5] for r in res])
        meta = np.concatenate([np.tile(np.array(r[:4]), (len(r[4]), 1)) for r in res])
        raws = {f"raw_s{r[0]}_g{r[2]}": r[6] for r in res if r[6] is not None}
        np.savez_compressed(outf, cov=cov, feat=feat, meta=meta, **raws)
        print("saved", outf, cov.shape, flush=True)


if __name__ == "__main__":
    main()

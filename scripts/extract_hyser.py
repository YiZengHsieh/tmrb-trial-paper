"""Download Hyser (PhysioNet hd-semg 2.0.0) 1-DoF and N-DoF recordings for one subject/session
and reduce each recording to window-level statistics, deleting raw files afterwards.

Per window (200 ms, hop 100 ms at 2048 Hz) we store:
  cov64  : 64x64 spatial covariance of the 2x2-block-averaged HD-sEMG (4 grids x 16 blocks)
  rms256 : RMS of all 256 monopolar channels (activation image)
  force  : mean force of the 5 fingers over the window (volts, raw sensor units)
Usage: python scripts/extract_hyser.py --subject 1 --session 1 --out data/hyser
"""
import argparse
import os
import sys
import urllib.request
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import wfdb  # noqa: E402

BASE = "https://physionet-open.s3.amazonaws.com/hd-semg/2.0.0"
FS, WIN, HOP = 2048, 410, 205


def fetch(url, dst):
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url, dst)
            return
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                raise
            print("retry", url, e, file=sys.stderr)


def grid_index(names):
    """Channel indices as (4, 8, 8), grids ordered ED, EP, FD, FP; rows/cols 1..8."""
    idx = np.zeros((4, 8, 8), int)
    order = {"ED": 0, "EP": 1, "FD": 2, "FP": 3}
    for k, n in enumerate(names):
        g, i, j = n.split("-")
        idx[order[g], int(i) - 1, int(j) - 1] = k
    return idx


def reduce_record(emg, force, gidx):
    n = emg.shape[0]
    starts = np.arange(0, n - WIN + 1, HOP)
    g = emg[:, gidx]  # (n, 4, 8, 8)
    blk = g.reshape(n, 4, 4, 2, 4, 2).mean(axis=(3, 5)).reshape(n, 64)
    covs, rms, frc = [], [], []
    fi = np.arange(force.shape[0]) / 100.0
    for s in starts:
        w = blk[s:s + WIN]
        w = w - w.mean(0)
        covs.append((w.T @ w / WIN).astype(np.float32))
        rms.append(np.sqrt((emg[s:s + WIN] ** 2).mean(0)).astype(np.float32))
        t0, t1 = s / FS, (s + WIN) / FS
        m = (fi >= t0) & (fi < t1)
        frc.append(force[m].mean(0).astype(np.float32))
    return np.stack(covs), np.stack(rms), np.stack(frc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, required=True)
    ap.add_argument("--session", type=int, default=1)
    ap.add_argument("--out", default="data/hyser")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = f"subject{a.subject:02d}_session{a.session}"
    outf = os.path.join(a.out, f"{tag}.npz")
    if os.path.exists(outf):
        print("exists", outf)
        return
    tmp = os.path.join(a.out, "tmp_" + tag)
    os.makedirs(tmp, exist_ok=True)
    jobs = [("1dof", f"finger{f}", s) for f in range(1, 6) for s in range(1, 4)] + \
           [("ndof", f"combination{c}", s) for c in range(1, 16) for s in range(1, 3)]
    res = {k: [] for k in ["cov", "rms", "force", "task", "label", "trial", "widx"]}
    gidx = None
    keep_example = a.subject == 1
    for t, (ds, lab, smp) in enumerate(jobs):
        stems = {}
        for kind in ["preprocess", "force"]:
            stem = f"{ds}_{kind}_{lab}_sample{smp}"
            for ext in ["hea", "dat"]:
                fetch(f"{BASE}/{ds}_dataset/{tag}/{stem}.{ext}", os.path.join(tmp, f"{stem}.{ext}"))
            stems[kind] = os.path.join(tmp, stem)
        r = wfdb.rdrecord(stems["preprocess"])
        emg = r.p_signal.astype(np.float32)
        if gidx is None:
            gidx = grid_index(r.sig_name)
        force = wfdb.rdrecord(stems["force"]).p_signal
        if keep_example and (lab, smp) in [("finger2", 1), ("combination3", 1)]:
            # keep a 6-s raw excerpt for signal figures
            np.savez_compressed(os.path.join(a.out, f"raw_{tag}_{lab}.npz"),
                                emg=emg[2048 * 8:2048 * 14], force=force, gidx=gidx)
        c, rm, fo = reduce_record(emg, force, gidx)
        n = len(c)
        res["cov"].append(c)
        res["rms"].append(rm)
        res["force"].append(fo)
        res["task"] += [ds] * n
        res["label"] += [lab] * n
        res["trial"] += [t] * n
        res["widx"] += list(range(n))
        for st in stems.values():
            for ext in ["hea", "dat"]:
                os.remove(f"{st}.{ext}")
        print(tag, ds, lab, smp, n, flush=True)
    np.savez_compressed(outf, cov=np.concatenate(res["cov"]), rms=np.concatenate(res["rms"]),
                        force=np.concatenate(res["force"]), task=np.array(res["task"]),
                        label=np.array(res["label"]), trial=np.array(res["trial"]),
                        widx=np.array(res["widx"]), gidx=gidx)
    os.rmdir(tmp)
    print("saved", outf)


if __name__ == "__main__":
    main()

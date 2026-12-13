"""Experiment 3 (Multimodal Gait Dataset): EMG-driven estimation of bilateral vertical ground
reaction force for exoskeleton / prosthesis assistance, generalising across walking speed.

Train on 0.5 and 0.75 m/s, test on 1.0 m/s. Only recordings whose force-plate stream covers the
EMG stream (duration difference < 1 s) are used, because the dataset does not document an
offset between the two streams.
Usage: python scripts/run_gait.py
"""
import argparse
import glob
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from card.data import r2_per_dof  # noqa: E402
from card.decoders import make_mlp, scaled  # noqa: E402
from card.kalman import kalman_filter  # noqa: E402
from card.riemann import gaussian_embed, mean_riemann, shrink, tangent_space  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression, RidgeCV  # noqa: E402
from sklearn.multioutput import MultiOutputRegressor  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402

L = 8  # 8 envelope samples = ~0.5 s history


def lagged(E):
    pad = np.vstack([np.repeat(E[:1], L - 1, 0), E])
    return np.stack([pad[i:i + len(E)] for i in range(L)], 1)  # (T, L, 12)


def spd_feats(E, mu0, sd0):
    W = (lagged(E) - mu0) / sd0
    mu = W.mean(1)
    Wc = W - mu[:, None, :]
    C = shrink(np.einsum("tli,tlj->tij", Wc, Wc) / L, 0.2) + 1e-3 * np.eye(W.shape[2])
    return gaussian_embed(C, mu)


def load_ok(f):
    d = np.load(f)
    sp = {}
    for s in ["0.5", "0.75", "1"]:
        if f"emg_{s}" in d.files:
            de, dfp = d[f"dur_{s}"]
            if abs(de - dfp) < 1.0:
                sp[s] = (d[f"emg_{s}"].astype(np.float64), d[f"grf_{s}"].astype(np.float64))
    return sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/gait")
    ap.add_argument("--out", default="results/gait")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    allres, keep = {}, {}
    files = sorted(glob.glob(os.path.join(a.data, "S*.npz")), key=lambda f: int(os.path.basename(f)[1:-4]))
    for f in files:
        subj = os.path.basename(f)[:-4]
        sp = load_ok(f)
        if not all(s in sp for s in ["0.5", "0.75", "1"]):
            continue
        Etr = np.vstack([sp["0.5"][0], sp["0.75"][0]])
        Ytr = np.vstack([sp["0.5"][1], sp["0.75"][1]])
        Ete, Yte = sp["1"]
        mu0, sd0 = Etr.mean(0), Etr.std(0) + 1e-12
        Ztr = np.vstack([lagged((sp[s][0] - mu0) / sd0).reshape(len(sp[s][0]), -1) for s in ["0.5", "0.75"]])
        Zte = lagged((Ete - mu0) / sd0).reshape(len(Ete), -1)
        Xtr0, Xte0 = (Etr - mu0) / sd0, (Ete - mu0) / sd0
        res, preds = {}, {}

        def rec(name, p, t0):
            res[name] = {"r2": float(r2_per_dof(Yte, p).mean()),
                         "rmse_bw": float(np.sqrt(((Yte - p) ** 2).mean())), "fit_s": time.time() - t0}
            preds[name] = p

        for name, m, Xa, Xb in [
            ("LR (instantaneous)", LinearRegression(), Xtr0, Xte0),
            ("TDNN-Ridge", RidgeCV(np.logspace(-2, 4, 13)), Ztr, Zte),
            ("kNN", scaled(KNeighborsRegressor(10)), Ztr, Zte),
            ("RF", RandomForestRegressor(200, min_samples_leaf=3, max_features=0.3, n_jobs=2, random_state=0), Ztr, Zte),
            ("HistGB", MultiOutputRegressor(HistGradientBoostingRegressor(random_state=0)), Ztr, Zte),
            ("MLP", scaled(make_mlp()), Ztr, Zte),
        ]:
            t0 = time.time(); rec(name, m.fit(Xa, Ytr).predict(Xb), t0)
        # CARD: Gaussian SPD embedding of the last 0.5 s, tangent space, MLP head, Kalman
        t0 = time.time()
        Str = np.vstack([spd_feats(sp[s][0], mu0, sd0) for s in ["0.5", "0.75"]])
        Ste = spd_feats(Ete, mu0, sd0)
        P = mean_riemann(Str[np.random.default_rng(0).choice(len(Str), 800, replace=False)])
        Ttr, Tte = tangent_space(Str, P), tangent_space(Ste, P)
        m = scaled(make_mlp()).fit(Ttr, Ytr)
        p = m.predict(Tte)
        rec("CARD (no KF)", p, t0)
        rec("CARD", kalman_filter(p, dt=0.0623, q=200.0, r=0.01), t0)
        allres[subj] = res
        print(subj, {k: round(v["r2"], 3) for k, v in res.items()}, flush=True)
        if len(keep) < 3:
            keep[subj] = {"y": Yte, **{k: preds[k] for k in ["CARD", "TDNN-Ridge", "MLP"]}}
    json.dump(allres, open(os.path.join(a.out, "gait.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.out, "gait_preds.npz"),
                        **{f"{s}|{k}": v for s, dd in keep.items() for k, v in dd.items()})


if __name__ == "__main__":
    main()

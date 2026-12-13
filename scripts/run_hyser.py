"""Experiment 1 (Hyser): train on single-finger (1-DoF) trials only, test on multi-finger (N-DoF).

For one subject this runs CARD, its ablations and 20 comparison decoders and writes
results/hyser/subjectXX.json (+ predictions of subject 1 for the figures).
Usage: python scripts/run_hyser.py --subject 1
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from card.data import active_fingers, load_hyser, nrmse_per_dof, r2_per_dof  # noqa: E402
from card.decoders import CARD, CascadeForest, rms_baselines, scaled, make_mlp  # noqa: E402
from card.kalman import filter_by_trial  # noqa: E402
from card.nets import CNNRegressor  # noqa: E402
from card.synth import rest_statistics, synthesize  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402

KF = dict(dt=0.1, q=5.0, r=0.02)


def evaluate(y, p, trials, af):
    r2 = r2_per_dof(y, p)
    out = {"r2": float(r2.mean()), "r2_finger": r2.tolist(),
           "nrmse": float(nrmse_per_dof(y, p).mean())}
    by_k = {}
    for k in sorted(set(len(v) for v in af.values())):
        ts = [t for t, v in af.items() if len(v) == k]
        m = np.isin(trials, ts)
        by_k[str(k)] = float(r2_per_dof(y[m], p[m]).mean())
    out["r2_by_k"] = by_k
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, required=True)
    ap.add_argument("--data", default="data/hyser")
    ap.add_argument("--out", default="results/hyser")
    ap.add_argument("--quick", action="store_true", help="CARD only (smoke test)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = load_hyser(os.path.join(a.data, f"subject{a.subject:02d}_session1.npz"))
    one, nd = D["task"] == "1dof", D["task"] == "ndof"
    y, tr = D["force"][nd], D["trial"][nd]
    af = active_fingers(y, tr)
    res, preds, times = {}, {}, {}

    def record(name, p, t0, kf=False):
        times[name] = time.time() - t0
        if kf:
            p = filter_by_trial(p, tr, **KF)
        res[name] = evaluate(y, p, tr, af)
        res[name]["fit_s"] = times[name]
        preds[name] = p.astype(np.float32)
        print(a.subject, name, round(res[name]["r2"], 3), round(times[name], 1), flush=True)

    Cs1, F1, G1 = D["cov"][one], D["force"][one], D["finger"][one]
    # ---- CARD and ablations ----
    t0 = time.time(); m = CARD(d=32, head="mlp").fit(Cs1, F1, G1); p = m.predict(D["cov"][nd])
    record("CARD (no KF)", p, t0)
    record("CARD", p, t0, kf=True)
    tlat = time.time(); m.predict(D["cov"][nd][:200]); res["CARD"]["latency_ms"] = (time.time() - tlat) / 200 * 1e3
    if a.quick:
        json.dump(res, open(os.path.join(a.out, f"subject{a.subject:02d}_quick.json"), "w"), indent=1)
        return
    for name, kw in [("CARD w/o synthesis", dict(synth=False)),
                     ("CARD d=16", dict(d=16)),
                     ("CARD d=24", dict(d=24)),
                     ("CARD linear head", dict(head="ridge")),
                     ("CARD k<=2 synthesis", dict(kmax=2))]:
        args = dict(d=32, head="mlp"); args.update(kw)
        t0 = time.time(); p = CARD(**args).fit(Cs1, F1, G1).predict(D["cov"][nd])
        record(name, p, t0, kf=True)
    # Euclidean (no tangent) covariance features with synthesis
    t0 = time.time()
    mc = CARD(d=32, head="mlp")
    rng = np.random.default_rng(0)
    w, V = np.linalg.eigh(Cs1.mean(0) / np.trace(Cs1.mean(0)) * 64)
    W = V[:, ::-1][:, :32]
    sc = np.trace(Cs1, axis1=1, axis2=2).mean() / 64
    Cc = W.T @ (Cs1 / sc) @ W
    Cs_, Fs_, _ = synthesize(Cc, F1, G1, 3 * len(Cc), rng, rest=rest_statistics(Cc, F1))
    iu = np.triu_indices(32)
    Xe = np.concatenate([Cc, Cs_])[:, iu[0], iu[1]]
    me = scaled(make_mlp()).fit(Xe, np.concatenate([F1, Fs_]))
    p = me.predict((W.T @ (D["cov"][nd] / sc) @ W)[:, iu[0], iu[1]])
    record("CARD Euclidean features", p, t0, kf=True)
    del mc
    # ---- comparison decoders on the 256-channel RMS vector ----
    X = D["rms"]
    for name, model in rms_baselines().items():
        t0 = time.time(); p = model.fit(X[one], F1).predict(X[nd]); record(name, p, t0)
    t0 = time.time(); p = CNNRegressor(D["gidx"]).fit(X[one], F1).predict(X[nd]); record("CNN-2D", p, t0)
    # tangent-space ridge (no synthesis, no compression)
    t0 = time.time(); p = CARD(d=None, synth=False, head="ridge").fit(Cs1, F1, G1).predict(D["cov"][nd])
    record("TS-Ridge", p, t0)
    # additive (power-domain) augmentation baselines, Yuan et al.-style
    rest = rest_statistics(X[one] ** 2, F1)
    Xs, Fs, _ = synthesize(None, F1, G1, 3 * one.sum(), np.random.default_rng(1), rest=rest,
                           mode="power", feats=X[one])
    Xa, Fa = np.vstack([X[one], Xs]), np.vstack([F1, Fs])
    t0 = time.time(); p = CascadeForest(60).fit(Xa, Fa).predict(X[nd]); record("DeepForest+AddAug", p, t0)
    t0 = time.time(); p = scaled(make_mlp()).fit(Xa, Fa).predict(X[nd]); record("MLP+AddAug", p, t0)
    t0 = time.time(); p = CNNRegressor(D["gidx"]).fit(Xa, Fa).predict(X[nd]); record("CNN-2D+AddAug", p, t0)
    json.dump(res, open(os.path.join(a.out, f"subject{a.subject:02d}.json"), "w"), indent=1)
    if a.subject == 1:
        np.savez_compressed(os.path.join(a.out, "preds_subject01.npz"), y=y, trial=tr,
                            names=np.array(list(preds)), **{f"p{i}": v for i, v in enumerate(preds.values())})


if __name__ == "__main__":
    main()

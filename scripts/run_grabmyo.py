"""Experiment 2 (GRABMyo): cross-day gesture decoding for prosthetic grasp selection.

Train on session 1 (day 1) of a participant, test on sessions 2 and 3 (days 8 and 29 in the
GRABMyo protocol). Riemannian re-centering uses only the unlabeled windows of each session.
Usage: python scripts/run_grabmyo.py --participant 1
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
from card.riemann import distance_riemann, mean_riemann, recenter, shrink, tangent_space  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402


class MDM:
    def fit(self, C, y):
        self.cl_ = np.unique(y)
        self.M_ = np.stack([mean_riemann(C[y == c][:400]) for c in self.cl_])
        return self

    def predict(self, C):
        d = np.stack([distance_riemann(M, C) for M in self.M_], 1)
        return self.cl_[d.argmin(1)]


def session_mean(C, rng):
    return mean_riemann(C[rng.choice(len(C), size=min(len(C), 1500), replace=False)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", type=int, required=True)
    ap.add_argument("--data", default="data/grabmyo")
    ap.add_argument("--out", default="results/grabmyo")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = np.load(os.path.join(a.data, f"participant{a.participant:02d}.npz"))
    meta, feat = d["meta"], d["feat"].astype(np.float64)
    C = shrink(d["cov"].astype(np.float64), 0.05)
    C = C / np.trace(C, axis1=1, axis2=2).mean() * C.shape[1]
    sess, y, trial = meta[:, 0], meta[:, 2], meta[:, 3]
    rng = np.random.default_rng(0)
    tr = sess == 1
    res, cms = {}, {}
    td = {
        "TD-LDA": LinearDiscriminantAnalysis(),
        "TD-SVM": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
        "TD-kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "TD-RF": RandomForestClassifier(200, n_jobs=2, random_state=0),
        "TD-MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128,), max_iter=300,
                                                                early_stopping=True, random_state=0)),
    }
    Ftd = feat.copy()
    Ftd[:, :32] = np.log(Ftd[:, :32] + 1e-9)
    for name, m in td.items():
        t0 = time.time(); m.fit(Ftd[tr], y[tr])
        for s in (2, 3):
            te = sess == s
            p = m.predict(Ftd[te])
            res.setdefault(name, {})[f"s{s}"] = float((p == y[te]).mean())
        res[name]["fit_s"] = time.time() - t0
    # Riemannian decoders, without and with per-session re-centering
    P = session_mean(C[tr], rng)
    for rc in (False, True):
        Cd = C.copy()
        if rc:
            for s in (1, 2, 3):
                m = sess == s
                Cd[m] = recenter(C[m], session_mean(C[m], rng))
            Pr = np.eye(C.shape[1])
        else:
            Pr = P
        T = tangent_space(Cd, Pr)
        sc = StandardScaler().fit(T[tr])
        suf = " + recentering" if rc else ""
        models = {"TS-LR" + suf: LogisticRegression(C=1.0, max_iter=2000),
                  "TS-SVM" + suf: SVC(C=10, gamma="scale"),
                  "MDM" + suf: None}
        for name, m in models.items():
            t0 = time.time()
            if m is None:
                m = MDM().fit(Cd[tr], y[tr])
                pred = {s: m.predict(Cd[sess == s]) for s in (2, 3)}
            else:
                m.fit(sc.transform(T[tr]), y[tr])
                pred = {s: m.predict(sc.transform(T[sess == s])) for s in (2, 3)}
            for s in (2, 3):
                res.setdefault(name, {})[f"s{s}"] = float((pred[s] == y[sess == s]).mean())
                if name == "TS-LR + recentering" or name == "TD-LDA":
                    pass
            res[name]["fit_s"] = time.time() - t0
            if name in ("TS-LR + recentering", "TS-LR"):
                for s in (2, 3):
                    cms[f"{name}|s{s}"] = confusion_matrix(y[sess == s], pred[s], labels=np.arange(1, 18)).tolist()
    for k, v in res.items():
        print(a.participant, k, {kk: round(vv, 3) for kk, vv in v.items()}, flush=True)
    json.dump({"acc": res, "cm": cms}, open(os.path.join(a.out, f"participant{a.participant:02d}.json"), "w"))
    if a.participant == 1:
        np.savez_compressed(os.path.join(a.out, "ts_participant01.npz"),
                            T0=tangent_space(C, P)[::4], T1=T[::4], y=y[::4], s=sess[::4])


if __name__ == "__main__":
    main()

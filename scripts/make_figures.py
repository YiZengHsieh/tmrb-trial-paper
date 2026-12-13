"""Generate every figure of the paper from data/ and results/ (PDF into figures/)."""
import glob
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from card.data import load_hyser  # noqa: E402
from card.kalman import closed_loop_radius, steady_state_gain  # noqa: E402
from card.riemann import distance_riemann, mean_riemann, shrink, tangent_space  # noqa: E402
from card.synth import rest_statistics, synthesize  # noqa: E402

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.linewidth": 0.6,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})
FING = ["thumb", "index", "middle", "ring", "little"]
GRIDS = ["ED", "EP", "FD", "FP"]
C_CARD, C_BASE, C_GT = "#b2182b", "#2166ac", "#222222"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=110)
    plt.close(fig)
    print("fig", name)


def grid_maps(rms, gidx, title, name, vmax=None):
    fig, ax = plt.subplots(1, 4, figsize=(6.4, 1.8))
    img = rms[gidx]  # (4, 8, 8)
    vmax = vmax or np.percentile(img, 99)
    for k in range(4):
        im = ax[k].imshow(img[k], cmap="inferno", vmin=0, vmax=vmax)
        ax[k].set_title(GRIDS[k], fontsize=8)
        ax[k].set_xticks([]); ax[k].set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.02, label="RMS (V, as stored)")
    fig.suptitle(title, fontsize=8, y=1.04)
    save(fig, name)


# ----------------------------------------------------------------- data-only figures
def data_figures():
    D = load_hyser("data/hyser/subject01_session1.npz")
    gidx, one, nd = D["gidx"], D["task"] == "1dof", D["task"] == "ndof"
    raw = np.load("data/hyser/raw_subject01_session1_finger2.npz")
    t = np.arange(raw["emg"].shape[0]) / 2048 + 8
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.0), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    chans = [gidx[g, 4, 4] for g in range(4)] + [gidx[g, 2, 6] for g in range(4)]
    for i, c in enumerate(chans):
        x = raw["emg"][:, c]; ax[0].plot(t, (x - x.mean()) / (8 * x.std()) + i, lw=0.3, color="k")
    ax[0].set_yticks(range(8)); ax[0].set_yticklabels([f"{GRIDS[i % 4]}-{'5-5' if i < 4 else '3-7'}" for i in range(8)], fontsize=6)
    ft = np.arange(raw["force"].shape[0]) / 100
    m = (ft >= 8) & (ft < 14)
    ax[1].plot(ft[m], raw["force"][m, 1] - np.median(raw["force"][:180, 1]), color=C_GT, lw=0.8)
    ax[1].set_ylabel("index (V)"); ax[1].set_xlabel("time (s)")
    ax[0].set_title("Hyser subject 1, 1-DoF index trial: monopolar HD-sEMG and index-finger force", fontsize=8)
    save(fig, "r01_hyser_raw")
    vmax = np.percentile(D["rms"][one], 99.5)
    for k in range(5):
        msk = one & (D["finger"] == k) & (np.abs(D["force"][:, k]) > 0.5)
        grid_maps(D["rms"][msk].mean(0), gidx, f"Hyser S1: mean HD-sEMG map, 1-DoF {FING[k]} (|f|>0.5)",
                  f"r0{k + 2}_map_{FING[k]}", vmax)
    # real vs synthesised N-DoF map
    trials = np.unique(D["trial"][nd])
    best = max(trials, key=lambda tr: np.percentile(np.abs(D["force"][D["trial"] == tr]), 90, axis=0).sum())
    mt = D["trial"] == best
    act = np.flatnonzero(np.percentile(np.abs(D["force"][mt]), 95, axis=0) > 0.25)
    hi = mt & (np.abs(D["force"][:, act]).min(1) > 0.3)
    grid_maps(D["rms"][hi].mean(0), gidx, f"Hyser S1: real N-DoF map ({D['label'][mt][0]}, fingers {'+'.join(FING[a] for a in act)})",
              "r07_map_ndof_real", vmax)
    rest_p = (D["rms"][one & (np.linalg.norm(D["force"], axis=1) < 0.05)] ** 2).mean(0)
    p = sum((D["rms"][one & (D["finger"] == a) & (np.abs(D["force"][:, a]) > 0.3)] ** 2).mean(0) for a in act)
    p = np.sqrt(np.maximum(p - (len(act) - 1) * rest_p, 0))
    grid_maps(p, gidx, "Hyser S1: synthesised map (power superposition of the same fingers' 1-DoF maps)",
              "r08_map_ndof_synth", vmax)
    # covariance heatmaps real vs synthesised
    covs = D["cov"] / (np.trace(D["cov"][one], axis1=1, axis2=2).mean() / 64)
    Cr = covs[hi].mean(0)
    Cs = sum(covs[one & (D["finger"] == a) & (np.abs(D["force"][:, a]) > 0.3)].mean(0) for a in act) \
        - (len(act) - 1) * covs[one & (np.linalg.norm(D["force"], axis=1) < 0.05)].mean(0)
    fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.2))
    v = np.percentile(np.abs(Cr), 99)
    for a_, M, ti in zip(ax, [Cr, Cs, Cr - Cs], ["real N-DoF", "covariance-additive synthesis", "difference"]):
        a_.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v); a_.set_title(ti, fontsize=8); a_.set_xticks([]); a_.set_yticks([])
    fig.suptitle("Hyser S1: 64x64 block-channel covariance (normalised units)", fontsize=8, y=1.03)
    save(fig, "r09_cov_real_vs_synth")
    # fidelity: distance of real N-DoF windows to synthesised vs to 1-DoF windows
    rng = np.random.default_rng(0)
    w, V = np.linalg.eigh(covs[one].mean(0)); W = V[:, ::-1][:, :32]
    comp = lambda C: shrink(W.T @ C @ W, 0.05)  # noqa: E731
    C1 = comp(covs[one]); F1 = D["force"][one]
    Cs_, Fs_, Ks_ = synthesize(C1, F1, D["finger"][one], 3000, rng, rest=rest_statistics(C1, F1))
    Cn = comp(covs[nd])[rng.choice(nd.sum(), 400, replace=False)]
    P = mean_riemann(C1[rng.choice(len(C1), 800, replace=False)])
    T1, Ts, Tn = tangent_space(C1, P), tangent_space(Cs_, P), tangent_space(Cn, P)
    from scipy.spatial.distance import cdist
    d1 = cdist(Tn, T1).min(1)
    ds = cdist(Tn, Ts).min(1)
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    ax.hist(d1, 30, alpha=0.6, label="nearest real 1-DoF window", color=C_BASE)
    ax.hist(ds, 30, alpha=0.6, label="nearest synthesised window", color=C_CARD)
    ax.set_xlabel("tangent-space distance to a real N-DoF window"); ax.set_ylabel("count"); ax.legend(fontsize=7)
    save(fig, "e08_synth_fidelity")
    json.dump({"median_d_1dof": float(np.median(d1)), "median_d_synth": float(np.median(ds))},
              open("results/synth_fidelity.json", "w"))
    # tangent-space PCA
    from sklearn.decomposition import PCA
    pca = PCA(2).fit(np.vstack([T1, Tn]))
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    a = pca.transform(T1[::4]); b = pca.transform(Ts[::3]); c = pca.transform(Tn)
    ax.scatter(*a.T, s=2, c=C_BASE, label="real 1-DoF", alpha=0.5)
    ax.scatter(*b.T, s=2, c=C_CARD, label="synthesised k-DoF", alpha=0.4)
    ax.scatter(*c.T, s=4, c="k", marker="x", lw=0.4, label="real N-DoF (test)")
    ax.legend(fontsize=6, markerscale=3); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("Hyser S1: tangent-space PCA", fontsize=8)
    save(fig, "r13_tangent_pca")
    # Kalman analysis (math figure)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3))
    ratios = np.logspace(-1, 4, 60)
    ax[0].semilogx(ratios, [closed_loop_radius(0.1, q, 1.0) for q in ratios], color=C_CARD)
    ax[0].set_xlabel("q / r"); ax[0].set_ylabel(r"spectral radius of $(I-KH)A$"); ax[0].axhline(1, ls="--", c="gray", lw=0.6)
    fr = np.linspace(0.01, 5, 300)
    for q in [1, 5, 50, 500]:
        A, H, K = steady_state_gain(0.1, q, 0.02)
        Mcl = (np.eye(2) - K @ H) @ A
        z = np.exp(1j * 2 * np.pi * fr * 0.1)
        g = [abs((H @ np.linalg.solve(zz * np.eye(2) - Mcl, zz * K))[0, 0]) for zz in z]
        ax[1].plot(fr, 20 * np.log10(g), label=f"q/r={q / 0.02:.0f}")
    ax[1].set_xlabel("frequency (Hz)"); ax[1].set_ylabel("|H| (dB)"); ax[1].legend(fontsize=6)
    save(fig, "e07_kalman")
    # GRABMyo raw
    g = np.load("data/grabmyo/participant01.npz")
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    for i, gst in enumerate([15, 16, 11]):
        x = g[f"raw_s1_g{gst}"]
        for c in range(0, 16, 3):
            ax.plot(np.arange(len(x)) / 2048 + 2.2 * i, x[:, c] / (6 * x.std()) + c / 3, lw=0.25, color="k")
    ax.set_xticks([1, 3.2, 5.4]); ax.set_xticklabels(["hand open", "hand close", "wrist ext."])
    ax.set_yticks([]); ax.set_title("GRABMyo participant 1, day 1: forearm sEMG (6 of 16 channels)", fontsize=8)
    save(fig, "r14_grabmyo_raw")
    # gait EMG envelopes
    d = np.load("data/gait/S10.npz")
    e, f = d["emg_1"], d["grf_1"]
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 2.8), sharex=True)
    tt = d["t_1"]; m = (tt > 20) & (tt < 26)
    names = ["R TA", "L TA", "R VL", "L VL", "R RF", "L RF", "R GM", "L GM", "R ST", "L ST", "R GL", "L GL"]
    for c in [0, 2, 6, 8]:
        ax[0].plot(tt[m], e[m, c] / e[:, c].max(), lw=0.8, label=names[c])
    ax[0].legend(fontsize=6, ncol=4); ax[0].set_ylabel("MAV (norm.)")
    ax[1].plot(tt[m], f[m, 0], color=C_GT, lw=0.8, label="left Fz"); ax[1].plot(tt[m], f[m, 1], color="gray", lw=0.8, label="right Fz")
    ax[1].set_ylabel("GRF (BW)"); ax[1].set_xlabel("time (s)"); ax[1].legend(fontsize=6)
    ax[0].set_title("Multimodal Gait Dataset S10, 1.0 m/s: EMG envelopes and vertical GRF", fontsize=8)
    save(fig, "r20_gait_emg")


# ----------------------------------------------------------------- result figures
def load_hyser_results():
    R = {}
    for f in sorted(glob.glob("results/hyser/subject*.json")):
        if "quick" in f:
            continue
        R[os.path.basename(f)[:9]] = json.load(open(f))
    return R


BASE20 = ["LR", "Ridge", "Lasso", "ElasticNet", "PLS", "BayesRidge", "KRR-RBF", "SVR-RBF", "kNN", "DTree",
          "RF", "ExtraTrees", "HistGB", "MLP", "NMF-Syn", "CNN-2D", "TS-Ridge", "DeepForest+AddAug",
          "MLP+AddAug", "CNN-2D+AddAug"]


def result_figures():
    R = load_hyser_results()
    subs = list(R)
    names = BASE20 + ["CARD"]
    mat = np.array([[R[s][n]["r2"] for s in subs] for n in names])
    med = np.median(mat, 1)
    lo, hi = np.percentile(mat, 25, 1), np.percentile(mat, 75, 1)
    order = np.argsort(med)
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    cols = [C_CARD if names[i] == "CARD" else ("#4393c3" if "Aug" in names[i] else "#9e9e9e") for i in order]
    ax.bar(range(len(order)), med[order], yerr=[med[order] - lo[order], hi[order] - med[order]], color=cols, capsize=1.5,
           error_kw={"lw": 0.5})
    ax.set_ylim(max(-1.0, lo.min() - 0.1), 1.0)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([names[i] for i in order], rotation=60, ha="right", fontsize=6)
    ax.set_ylabel(r"N-DoF $R^2$ (median, IQR)"); ax.set_title(f"Hyser, train 1-DoF / test N-DoF, {len(subs)} subjects", fontsize=8)
    save(fig, "e01_hyser_bars")
    # by number of active fingers
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    for n, c in [("CARD", C_CARD), ("CARD w/o synthesis", "#f4a582"), ("Ridge", C_BASE), ("MLP+AddAug", "#4393c3"), ("MLP", "#9e9e9e")]:
        ks = sorted({k for s in subs for k in R[s][n]["r2_by_k"]}, key=int)
        mu = [np.nanmedian([R[s][n]["r2_by_k"].get(k, np.nan) for s in subs]) for k in ks]
        ax.plot([int(k) for k in ks], mu, "o-", ms=3, label=n, color=c)
    ax.set_xlabel("active fingers in N-DoF trial"); ax.set_ylabel(r"median $R^2$"); ax.legend(fontsize=6)
    save(fig, "e02_by_k")
    # ablation
    abl = ["CARD", "CARD (no KF)", "CARD w/o synthesis", "CARD k<=2 synthesis", "CARD linear head",
           "CARD Euclidean features", "CARD d=16", "CARD d=24"]
    m2 = np.array([[R[s][n]["r2"] for s in subs] for n in abl])
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ax.barh(range(len(abl))[::-1], np.median(m2, 1), xerr=[np.median(m2, 1) - np.percentile(m2, 25, 1), np.percentile(m2, 75, 1) - np.median(m2, 1)], color=[C_CARD] + ["#f4a582"] * (len(abl) - 1),
            error_kw={"lw": 0.5}, capsize=1.5)
    ax.set_yticks(range(len(abl))[::-1]); ax.set_yticklabels(abl, fontsize=6); ax.set_xlabel(r"N-DoF $R^2$ (median, IQR)")
    save(fig, "e03_ablation")
    # per-subject scatter
    best = max(BASE20, key=lambda n: np.median([R[s][n]["r2"] for s in subs]))
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    x = [R[s][best]["r2"] for s in subs]; y = [R[s]["CARD"]["r2"] for s in subs]
    ax.scatter(x, y, c=C_CARD, s=14)
    for xi, yi, s in zip(x, y, subs):
        ax.annotate(s[-2:], (xi, yi), fontsize=5)
    lo, hi = min(x + y) - 0.05, max(x + y) + 0.05
    ax.plot([lo, hi], [lo, hi], "--", c="gray", lw=0.6); ax.set_xlabel(f"best comparison ({best}) $R^2$"); ax.set_ylabel(r"CARD $R^2$")
    save(fig, "e04_scatter")
    json.dump({"best_baseline": best}, open("results/best_baseline.json", "w"))
    # time vs accuracy
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    for n in names:
        tt = np.mean([R[s][n]["fit_s"] for s in subs]); rr = np.median([R[s][n]["r2"] for s in subs])
        ax.scatter(tt, rr, s=10, c=C_CARD if n == "CARD" else "#777")
        ax.annotate(n, (tt, rr), fontsize=4.5)
    ax.set_xscale("log"); ax.set_xlabel("training time per subject (s)"); ax.set_ylabel(r"median $R^2$"); ax.set_ylim(bottom=max(-1, ax.get_ylim()[0]))
    save(fig, "e09_time_vs_r2")
    # force tracking examples (subject 1)
    P = np.load("results/hyser/preds_subject01.npz")
    pn = list(P["names"]); y = P["y"]; tr = P["trial"]
    pc, pr, pm = P[f"p{pn.index('CARD')}"], P[f"p{pn.index('Ridge')}"], P[f"p{pn.index('MLP+AddAug')}"]
    trials = np.unique(tr)
    picks = sorted(trials, key=lambda t: -np.abs(y[tr == t]).sum())[:3]
    for j, t in enumerate(picks):
        m = tr == t
        tt = np.arange(m.sum()) * 0.1
        fig, ax = plt.subplots(5, 1, figsize=(6.4, 3.6), sharex=True)
        for k in range(5):
            ax[k].plot(tt, y[m, k], color=C_GT, lw=0.9, label="measured")
            ax[k].plot(tt, pc[m, k], color=C_CARD, lw=0.8, label="CARD")
            if j == 2:
                ax[k].plot(tt, pr[m, k], color=C_BASE, lw=0.6, label="Ridge")
                ax[k].plot(tt, pm[m, k], color="#4393c3", lw=0.6, ls="--", label="MLP+AddAug")
            ax[k].set_ylabel(FING[k], fontsize=6); ax[k].tick_params(labelsize=6)
        ax[0].legend(fontsize=5, ncol=4, loc="upper right"); ax[-1].set_xlabel("time (s)")
        ax[0].set_title(f"Hyser S1, N-DoF trial {int(t)}: normalised finger forces", fontsize=8)
        save(fig, f"r1{j}_force_trial{j + 1}")
    # GRABMyo
    G = {os.path.basename(f)[:13]: json.load(open(f)) for f in sorted(glob.glob("results/grabmyo/participant*.json"))}
    meth = list(next(iter(G.values()))["acc"].keys())
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    xx = np.arange(len(meth))
    for i, s in enumerate(["s2", "s3"]):
        mu = [np.mean([G[p]["acc"][mm][s] for p in G]) for mm in meth]
        sd = [np.std([G[p]["acc"][mm][s] for p in G]) for mm in meth]
        ax.bar(xx + 0.4 * i, mu, 0.4, yerr=sd, label=f"test session {s[1]}", color=["#92c5de", C_BASE][i],
               error_kw={"lw": 0.5}, capsize=1.5)
    ax.set_xticks(xx + 0.2); ax.set_xticklabels(meth, rotation=40, ha="right", fontsize=6); ax.set_ylabel("window accuracy")
    ax.legend(fontsize=6); ax.set_title(f"GRABMyo, train day 1, {len(G)} participants, 17 gestures", fontsize=8)
    save(fig, "e05_grabmyo")
    for key, nm in [("TS-LR|s3", "r15_cm_tslr"), ("TS-LR + recentering|s3", "r16_cm_tslr_rc")]:
        cm = np.sum([np.array(G[p]["cm"][key]) for p in G], 0).astype(float)
        cm /= cm.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(3.0, 2.7))
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(17)); ax.set_xticklabels(range(1, 18), fontsize=5)
        ax.set_yticks(range(17)); ax.set_yticklabels(range(1, 18), fontsize=5)
        ax.set_xlabel("predicted gesture"); ax.set_ylabel("true gesture")
        ax.set_title(("TS-LR" if "+" not in key else "TS-LR + Riemannian re-centring") + ", session 3", fontsize=7)
        fig.colorbar(im, fraction=0.046)
        save(fig, nm)
    T = np.load("results/grabmyo/ts_participant01.npz")
    from sklearn.decomposition import PCA
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
    for a_, key, ti in zip(ax, ["T0", "T1"], ["tangent space at day-1 mean", "after per-session re-centring"]):
        Z = PCA(2).fit_transform(T[key])
        for s, c in zip([1, 2, 3], ["#1b9e77", "#d95f02", "#7570b3"]):
            mm = T["s"] == s
            a_.scatter(*Z[mm].T, s=1, c=c, label=f"session {s}", alpha=0.5)
        a_.set_title(ti, fontsize=7); a_.set_xticks([]); a_.set_yticks([])
    ax[0].legend(fontsize=6, markerscale=5)
    fig.suptitle("GRABMyo participant 1: forearm sEMG covariances, coloured by session", fontsize=8, y=1.02)
    save(fig, "r17_grabmyo_recenter")
    # gait
    Gt = json.load(open("results/gait/gait.json"))
    gm = list(next(iter(Gt.values())).keys())
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ax.boxplot([[Gt[s][m]["r2"] for s in Gt] for m in gm], showfliers=False)
    ax.set_xticks(range(1, len(gm) + 1)); ax.set_xticklabels(gm, rotation=40, ha="right", fontsize=6); ax.set_ylabel(r"GRF $R^2$ at 1.0 m/s")
    ax.set_title(f"Gait, train 0.5/0.75 m/s, {len(Gt)} subjects", fontsize=8)
    save(fig, "e06_gait")
    Pg = np.load("results/gait/gait_preds.npz")
    subs_g = sorted({k.split("|")[0] for k in Pg.files})
    for j, s in enumerate(subs_g[:2]):
        y = Pg[f"{s}|y"]; tt = np.arange(len(y)) * 0.0623; m = (tt > 20) & (tt < 28)
        fig, ax = plt.subplots(2, 1, figsize=(6.4, 2.6), sharex=True)
        for k, nm in enumerate(["left", "right"]):
            ax[k].plot(tt[m], y[m, k], color=C_GT, lw=0.9, label="force plate")
            ax[k].plot(tt[m], Pg[f"{s}|CARD"][m, k], color=C_CARD, lw=0.8, label="CARD")
            ax[k].plot(tt[m], Pg[f"{s}|TDNN-Ridge"][m, k], color=C_BASE, lw=0.6, ls="--", label="TDNN-Ridge")
            ax[k].set_ylabel(f"{nm} Fz (BW)", fontsize=7)
        ax[0].legend(fontsize=6, ncol=3); ax[1].set_xlabel("time (s)")
        ax[0].set_title(f"Multimodal Gait Dataset {s}, unseen speed 1.0 m/s", fontsize=8)
        save(fig, f"r{18 + j}_gait_{'ab'[j]}")


def teaser():
    """Fig. 1: real Hyser data -> CAS -> decoded multi-finger force (subject 1)."""
    D = load_hyser("data/hyser/subject01_session1.npz")
    gidx, one, nd = D["gidx"], D["task"] == "1dof", D["task"] == "ndof"
    P = np.load("results/hyser/preds_subject01.npz")
    pn = list(P["names"]); y = P["y"]; tr = P["trial"]; pc = P[f"p{pn.index('CARD')}"]
    t = sorted(np.unique(tr), key=lambda t: -np.abs(y[tr == t]).sum())[0]
    act = np.flatnonzero(np.percentile(np.abs(y[tr == t]), 95, axis=0) > 0.25)[:3]
    g = 1  # EP grid
    fig = plt.figure(figsize=(7.0, 2.3))
    gs = fig.add_gridspec(2, len(act) + 3, width_ratios=[1] * (len(act) + 2) + [3.2], hspace=0.45, wspace=0.25)
    v = np.percentile(D["rms"][one][:, gidx[g]], 99)
    rest_p = (D["rms"][one & (np.linalg.norm(D["force"], axis=1) < 0.05)] ** 2).mean(0)
    acc = 0
    for j, a in enumerate(act):
        ax = fig.add_subplot(gs[0, j])
        m = (D["rms"][one & (D["finger"] == a) & (np.abs(D["force"][:, a]) > 0.3)] ** 2).mean(0)
        acc = acc + m
        ax.imshow(np.sqrt(m)[gidx[g]], cmap="inferno", vmin=0, vmax=v); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"1-DoF {FING[a]}", fontsize=7)
    syn = np.sqrt(np.maximum(acc - (len(act) - 1) * rest_p, 0))
    ax = fig.add_subplot(gs[1, 0]); ax.imshow(syn[gidx[g]], cmap="inferno", vmin=0, vmax=v)
    ax.set_title("synthesised", fontsize=7); ax.set_xticks([]); ax.set_yticks([])
    lab = D["label"][D["trial"] == t]
    hi = (D["trial"] == t) & (np.abs(D["force"][:, act]).min(1) > 0.25)
    if hi.sum() == 0:
        hi = D["trial"] == t
    ax = fig.add_subplot(gs[1, 1]); ax.imshow(D["rms"][hi].mean(0)[gidx[g]], cmap="inferno", vmin=0, vmax=v)
    ax.set_title("real multi-DoF", fontsize=7); ax.set_xticks([]); ax.set_yticks([])
    ax = fig.add_subplot(gs[:, -1])
    m = tr == t; tt = np.arange(m.sum()) * 0.1
    for k, c in zip(act, ["#1b9e77", "#d95f02", "#7570b3"]):
        ax.plot(tt, y[m, k], color=c, lw=1.0, label=f"{FING[k]} measured")
        ax.plot(tt, pc[m, k], color=c, lw=0.8, ls="--", label=f"{FING[k]} CARD")
    ax.set_xlabel("time (s)", fontsize=7); ax.set_ylabel("normalised force", fontsize=7); ax.tick_params(labelsize=6)
    ax.legend(fontsize=5, ncol=2, loc="lower right")
    ax.set_title("decoded multi-finger force (never seen in training)", fontsize=7)
    save(fig, "teaser")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("data", "all"):
        data_figures()
    if what in ("results", "all"):
        result_figures()
        teaser()

"""Write LaTeX table bodies (tables/*.tex) and a summary JSON from results/*.json.

Every number in the paper's result tables comes from this script."""
import glob
import json
import os

import numpy as np

os.makedirs("tables", exist_ok=True)
FING = ["Thumb", "Index", "Middle", "Ring", "Little"]

# method -> (family, citation key of the original algorithm)
REF = {
    "LR": ("linear", "hudgins1993"), "Ridge": ("linear", "hoerl2000"), "Lasso": ("linear", "tibshirani1996"),
    "ElasticNet": ("linear", "zou2005"), "PLS": ("linear", "wold2001"), "BayesRidge": ("linear", "pedregosa2011"),
    "KRR-RBF": ("kernel", "hahne2014"), "SVR-RBF": ("kernel", "smola2004"), "kNN": ("instance", "pedregosa2011"),
    "DTree": ("tree", "pedregosa2011"), "RF": ("tree", "breiman2001"), "ExtraTrees": ("tree", "geurts2006"),
    "HistGB": ("tree", "friedman2001"), "MLP": ("neural", "ameri2019"), "NMF-Syn": ("synergy", "jiang2009"),
    "CNN-2D": ("neural", "geng2016"), "TS-Ridge": ("Riemannian", "barachant2012"),
    "DeepForest+AddAug": ("tree+aug.", "yuan2024additive"), "MLP+AddAug": ("neural+aug.", "yuan2024additive"),
    "CNN-2D+AddAug": ("neural+aug.", "yuan2024additive"),
}
BASE20 = list(REF)


def ms(a, d=3):
    a = np.asarray(a, float)
    return f"{np.nanmean(a):.{d}f}$\\pm${np.nanstd(a):.{d}f}"


def hyser():
    R = {os.path.basename(f)[:9]: json.load(open(f)) for f in sorted(glob.glob("results/hyser/subject*.json"))}
    subs = list(R)
    S = {"n_subjects": len(subs)}
    names = BASE20 + ["CARD (no KF)", "CARD"]
    rows = []
    for n in names:
        r2 = [R[s][n]["r2"] for s in subs]
        rows.append((n, np.median(r2), r2, [R[s][n]["nrmse"] for s in subs], [R[s][n]["fit_s"] for s in subs]))
    best_base = max(BASE20, key=lambda n: np.median([R[s][n]["r2"] for s in subs]))
    S["best_baseline"] = best_base
    out = []
    for n, _, r2, nr, ft in sorted(rows, key=lambda x: x[1]):
        fam, ref = REF.get(n, ("proposed", None))
        cite = f"\\cite{{{ref}}}" if ref else "this work"
        name = f"\\textbf{{{n}}}" if n.startswith("CARD") else n
        out.append(f"{name} & {fam} & {cite} & {np.median(r2):.3f} & {ms(r2, 2)} & {ms(nr)} & {np.mean(ft):.1f} \\\\")
        S[f"r2|{n}"] = float(np.mean(r2)); S[f"r2sd|{n}"] = float(np.std(r2)); S[f"nrmse|{n}"] = float(np.mean(nr))
        S[f"r2med|{n}"] = float(np.median(r2))
    open("tables/hyser_main.tex", "w").write("\n".join(out) + "\n")
    # paired sign test / wilcoxon CARD vs best baseline
    from scipy.stats import wilcoxon
    a = [R[s]["CARD"]["r2"] for s in subs]; b = [R[s][best_base]["r2"] for s in subs]
    S["wins_vs_best"] = int(np.sum(np.array(a) > np.array(b)))
    try:
        S["wilcoxon_p"] = float(wilcoxon(a, b).pvalue)
    except ValueError:
        S["wilcoxon_p"] = float("nan")
    # ablation
    abl = [("CARD", "full model"), ("CARD (no KF)", "without Kalman smoothing"),
           ("CARD w/o synthesis", "without synthesis (CAS)"),
           ("CARD k<=2 synthesis", "synthesis limited to pairs"), ("CARD linear head", "ridge head instead of MLP"),
           ("CARD Euclidean features", "Euclidean cov. features + CAS"),
           ("CARD d=24", "compression d=24"), ("CARD d=16", "compression d=16")]
    out = []
    full = np.mean([R[s]["CARD"]["r2"] for s in subs])
    for n, desc in abl:
        r2 = [R[s][n]["r2"] for s in subs]
        out.append(f"{desc} & {np.median(r2):.3f} & {ms(r2)} & {np.mean(r2) - full:+.3f} & {ms([R[s][n]['nrmse'] for s in subs])} \\\\")
        S[f"r2|{n}"] = float(np.mean(r2)); S[f"r2med|{n}"] = float(np.median(r2))
    open("tables/hyser_ablation.tex", "w").write("\n".join(out) + "\n")
    # per finger
    out = []
    for n in ["Ridge", best_base, "MLP+AddAug", "DeepForest+AddAug", "CARD w/o synthesis", "CARD"]:
        pf = np.median(np.array([R[s][n]["r2_finger"] for s in subs]), 0)
        nm = f"\\textbf{{{n}}}" if n == "CARD" else n
        out.append(nm + " & " + " & ".join(f"{v:.3f}" for v in pf) + " \\\\")
    open("tables/hyser_finger.tex", "w").write("\n".join(dict.fromkeys(out)) + "\n")
    # by k
    ks = sorted({k for s in subs for k in R[s]["CARD"]["r2_by_k"]}, key=int)
    out = []
    for n in ["Ridge", best_base, "MLP+AddAug", "CARD w/o synthesis", "CARD"]:
        vals = [np.nanmedian([R[s][n]["r2_by_k"].get(k, np.nan) for s in subs]) for k in ks]
        nm = f"\\textbf{{{n}}}" if n == "CARD" else n
        out.append(nm + " & " + " & ".join(f"{v:.3f}" for v in vals) + " \\\\")
    cnt = [sum(1 for s in subs for _ in [0] if k in R[s]["CARD"]["r2_by_k"]) for k in ks]
    S["k_values"] = ks
    head = ("\\begin{tabular}{@{}l" + "c" * len(ks) + "@{}}\n\\toprule\nMethod & \\multicolumn{%d}{c}{number of active fingers} \\\\\n & " % len(ks)
            + " & ".join(ks) + " \\\\ \\midrule\n")
    open("tables/hyser_byk.tex", "w").write(head + "\n".join(dict.fromkeys(out)) + "\n\\bottomrule\n\\end{tabular}\n")
    S["latency_ms"] = float(np.mean([R[s]["CARD"].get("latency_ms", np.nan) for s in subs]))
    S["fit_s_card"] = float(np.mean([R[s]["CARD"]["fit_s"] for s in subs]))
    S["per_subject_card"] = [round(R[s]["CARD"]["r2"], 3) for s in subs]
    S["per_subject_best"] = [round(R[s][best_base]["r2"], 3) for s in subs]
    _ = cnt
    return S


def grabmyo():
    G = {os.path.basename(f)[:13]: json.load(open(f)) for f in sorted(glob.glob("results/grabmyo/participant*.json"))}
    meth = list(next(iter(G.values()))["acc"].keys())
    S = {"n_grab": len(G)}
    base = [m for m in meth if "recentering" not in m]
    out = []
    for m in base:
        r = [m]
        for mm in [m, m + " + recentering"]:
            if mm not in meth:
                r += ["--", "--"]; continue
            for s in ["s2", "s3"]:
                v = [G[p]["acc"][mm][s] for p in G]
                r.append(ms(v)); S[f"acc|{mm}|{s}"] = float(np.mean(v))
        out.append(" & ".join(r) + " \\\\")
    open("tables/grabmyo.tex", "w").write("\n".join(out) + "\n")
    return S


def gait():
    Gt = json.load(open("results/gait/gait.json"))
    meth = list(next(iter(Gt.values())).keys())
    S = {"n_gait": len(Gt)}
    out = []
    for m in meth:
        r2 = [Gt[s][m]["r2"] for s in Gt]; nr = [Gt[s][m]["rmse_bw"] for s in Gt]
        nm = f"\\textbf{{{m}}}" if m == "CARD" else m
        out.append(f"{nm} & {ms(r2)} & {np.median(r2):.3f} & {ms(nr)} \\\\")
        S[f"gaitmed|{m}"] = float(np.median(r2))
        S[f"gait|{m}"] = float(np.mean(r2))
    open("tables/gait.tex", "w").write("\n".join(out) + "\n")
    return S


if __name__ == "__main__":
    S = {}
    for f in (hyser, grabmyo, gait):
        try:
            S.update(f())
        except Exception as e:  # noqa: BLE001
            print("skip", f.__name__, e)
    json.dump(S, open("results/summary.json", "w"), indent=1)
    # numeric macros used in the running text
    def g(k, d=3):
        v = S.get(k)
        return "??" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"
    bb = S.get("best_baseline", "??")
    mac = {
        "NSubj": str(S.get("n_subjects", "??")), "NGrab": str(S.get("n_grab", "??")), "NGait": str(S.get("n_gait", "??")),
        "RCard": g("r2|CARD"), "MCard": g("r2med|CARD"), "MBest": g(f"r2med|{bb}"), "MNoSynth": g("r2med|CARD w/o synthesis"),
        "MMLP": g("r2med|MLP"), "MMLPAug": g("r2med|MLP+AddAug"), "MCNN": g("r2med|CNN-2D"), "MCNNAug": g("r2med|CNN-2D+AddAug"),
        "MCardNoKF": g("r2med|CARD (no KF)"), "MDFAug": g("r2med|DeepForest+AddAug"), "MRidge": g("r2med|Ridge"), "RCardSD": g("r2sd|CARD"), "RCardNoKF": g("r2|CARD (no KF)"),
        "RNoSynth": g("r2|CARD w/o synthesis"), "RBest": g(f"r2|{bb}"), "BestName": bb,
        "RRidge": g("r2|Ridge"), "RMLP": g("r2|MLP"), "RMLPAug": g("r2|MLP+AddAug"), "RDFAug": g("r2|DeepForest+AddAug"),
        "RCNN": g("r2|CNN-2D"), "RCNNAug": g("r2|CNN-2D+AddAug"), "RTS": g("r2|TS-Ridge"), "REucl": g("r2|CARD Euclidean features"),
        "RLin": g("r2|CARD linear head"), "RKtwo": g("r2|CARD k<=2 synthesis"),
        "NCard": g("nrmse|CARD"), "NBest": g(f"nrmse|{bb}"),
        "Wins": str(S.get("wins_vs_best", "??")), "PWil": g("wilcoxon_p", 4),
        "Lat": g("latency_ms", 2), "FitCard": g("fit_s_card", 0),
        "GTslrS": g("acc|TS-LR|s3"), "GTslrRcS": g("acc|TS-LR + recentering|s3"),
        "GTsvmS": g("acc|TS-SVM|s3"), "GTsvmRcS": g("acc|TS-SVM + recentering|s3"),
        "GTslrT": g("acc|TS-LR|s2"), "GTslrRcT": g("acc|TS-LR + recentering|s2"),
        "GTsvmT": g("acc|TS-SVM|s2"), "GTsvmRcT": g("acc|TS-SVM + recentering|s2"),
        "GLdaT": g("acc|TD-LDA|s2"), "GLdaS": g("acc|TD-LDA|s3"),
        "GaCard": g("gaitmed|CARD"), "GaKnn": g("gaitmed|kNN"), "GaRF": g("gaitmed|RF"), "GaLR": g("gaitmed|LR (instantaneous)"),
        "GaTd": g("gaitmed|TDNN-Ridge"), "GaMLP": g("gaitmed|MLP"),
    }
    try:
        fid = json.load(open("results/synth_fidelity.json"))
        mac["DOne"] = f"{fid['median_d_1dof']:.2f}"; mac["DSyn"] = f"{fid['median_d_synth']:.2f}"
    except OSError:
        pass
    with open("tables/numbers.tex", "w") as f:
        for k, v in mac.items():
            f.write(f"\\newcommand{{\\v{k}}}{{{v}}}\n")
    print(json.dumps(S, indent=1))

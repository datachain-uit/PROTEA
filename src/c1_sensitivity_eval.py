"""
c1_sensitivity_eval.py: analysis of the C1 sensitivity as registered in prereg/prereg_c1_sensitivity.yaml.

    python src/c1_sensitivity_eval.py            # reads results/c1_sensitivity/*_cpu.csv, Gate 0 (gate0/AB, gate0/AC), K2 (results/k2)
    python src/c1_sensitivity_eval.py --floor    # reads only the shuffled-label files

Main tests (Holm family of 4 tests): delta = PR-AUC(ZS_MID) - PR-AUC(ZS_C1), paired by split, for the 4 Gate 0
directions (A->B, B->A, A->C, C->A); 95% CI with the Nadeau-Bengio correction (0.25). Conclusion "C1 has a substantial
effect" when |delta| >= 0.02 and Holm-adjusted p < 0.05.
Secondary (descriptive, does not change registered conclusions): ZS_MID - strongest target-only baseline at k in
{10, 20, 50}, for Gate 0 (4 directions) and K2-L0 (target A, sources B and C); Holm within each setting; the same tests
with ZS_C1 for comparison.
"""
import glob, sys
import numpy as np
import pandas as pd
from scipy import stats

RATIO = 0.25
TO = ["LR", "RF", "XGB", "XGB_SMALLK", "CAT", "STACK", "LightGBM", "AdaBoost", "TabPFN"]
G0_DIR = {"AB": "results/gate0/AB", "AC": "results/gate0/AC"}


def corrected(d):
    d = np.asarray(d, float); J = len(d); se = np.sqrt(1 / J + RATIO) * d.std(ddof=1)
    p = 2 * stats.t.sf(abs(d.mean() / se), J - 1) if se > 0 else np.nan
    h = stats.t.ppf(.975, J - 1) * se
    return d.mean(), d.mean() - h, d.mean() + h, p


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1, run)
    return adj


def target_only():
    """PR-AUC by (setting, target, source, method, k, split) of the target-only baselines."""
    out = []
    for pair, d in G0_DIR.items():
        fs = [f for f in glob.glob(f"{d}/results_gate0_*.csv") if "_tie_" not in f and "tbhtl" not in f]
        r = pd.concat([pd.read_csv(f, dtype={"k": str}) for f in fs])
        r = r[r.method.isin(TO)]
        dom = sorted(set(pair))
        r["source"] = r.target.map({dom[0]: dom[1], dom[1]: dom[0]}); r["setting"] = "Gate 0"
        out.append(r[["setting", "target", "source", "method", "k", "rep", "pr_auc"]])
    fs = [f for f in glob.glob("results/k2/results_k2_*.csv") if "shuffled" not in f]
    if fs:
        r = pd.concat([pd.read_csv(f, dtype={"k": str}) for f in fs])
        r = r[(r.level == "L0") & r.source.isin(["B", "C"]) & r.method.isin(TO)]
        r = r.groupby(["target", "source", "method", "k", "rep"]).pr_auc.mean().reset_index()   # mean over draws
        r["setting"] = "K2-L0"
        out.append(r)
    return pd.concat(out, ignore_index=True)


def main(floor=False):
    fs = sorted(glob.glob("results/c1_sensitivity/results_c1_*.csv"))
    fs = [f for f in fs if ("shuffled" in f) == floor and "zs_check" not in f]
    z = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    print("Files:", [f.split("/")[-1] for f in fs])
    if floor:
        print(z.groupby(["source", "target", "method"]).agg(pr_auc=("pr_auc", "mean"), positive_rate=("pos_rate_test", "mean")).round(3))
        return
    W = z.pivot_table(index=["source", "target", "rep"], columns="method", values="pr_auc")
    rows = []
    for (s, t), g in W.groupby(level=[0, 1]):
        mean, lo, hi, p = corrected(g["ZS_MID"] - g["ZS_C1"])
        rho = z[(z.source == s) & (z.target == t) & (z.method == "ZS_MID")].spearman_c1_mid.mean()
        rows.append(dict(direction=f"{s}->{t}", zs_c1=g["ZS_C1"].mean(), zs_mid=g["ZS_MID"].mean(), delta=mean,
                         ci_lo=lo, ci_hi=hi, p=p, spearman_mean=rho))
    M = pd.DataFrame(rows); M["p_holm"] = holm(M.p.to_numpy())
    M["substantial_effect"] = (M.delta.abs() >= 0.02) & (M.p_holm < 0.05)
    pd.set_option("display.width", 220)
    print("MAIN TESTS - ZS_MID - ZS_C1:"); print(M.round(4).to_string(index=False))
    T = target_only(); sec = []
    for setting, tg, sr in [("Gate 0", t, s) for s, t in W.index.droplevel(2).unique()] + [("K2-L0", "A", "B"), ("K2-L0", "A", "C")]:
        b = T[(T.setting == setting) & (T.target == tg) & (T.source == sr)]
        if b.empty:
            continue
        B_ = b.pivot_table(index=["method", "k"], columns="rep", values="pr_auc")
        has_tabpfn = (b.method == "TabPFN").any()
        part = []
        for k in ["10", "20", "50"]:
            cand = {m: B_.loc[(m, k)].mean() for m in TO if (m, k) in B_.index}
            best = max(cand, key=cand.get)
            for zm in ["ZS_MID", "ZS_C1"]:
                zz = W.loc[(sr, tg)][zm]
                dd = (zz - B_.loc[(best, k)]).dropna()
                mean, lo, hi, p = corrected(dd)
                part.append(dict(setting=setting, direction=f"{sr}->{tg}", k=int(k), zs=zm, vs=best, delta=mean,
                                 ci_lo=lo, ci_hi=hi, p=p, has_TabPFN=has_tabpfn))
        P_ = pd.DataFrame(part)
        for zm in ["ZS_MID", "ZS_C1"]:
            idx = P_.zs == zm
            P_.loc[idx, "p_holm"] = holm(P_.loc[idx, "p"].to_numpy())
        sec.append(P_)
    S = pd.concat(sec, ignore_index=True)
    S["meets_GO_like"] = (S.delta >= 0.02) & (S.p_holm < 0.05)
    print("\nSECONDARY (descriptive) - ZS - strongest target-only baseline:"); print(S.round(4).to_string(index=False))
    M.to_csv("results/c1_sensitivity/c1_main_tests.csv", index=False)
    S.to_csv("results/c1_sensitivity/c1_secondary_tests.csv", index=False)


if __name__ == "__main__":
    main("--floor" in sys.argv)

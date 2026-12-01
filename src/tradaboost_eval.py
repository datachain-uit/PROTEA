"""
tradaboost_eval.py: analysis of the TrAdaBoost comparison family as registered in prereg/prereg_tradaboost.yaml.

    python src/tradaboost_eval.py                 # results/tradaboost + Gate 0 (gate0/AB, gate0/AC) + amended K2 (results/k2)
    python src/tradaboost_eval.py --floor         # reads only the shuffled-label TRADA files (floor check)

Main tests - a separate Holm family of 18 tests: delta = PR-AUC(TRADA) - PR-AUC(strongest target-only baseline at the
same k), k in {10, 20, 50}, for the 4 Gate 0 directions (A->B, B->A, A->C, C->A) and the 2 K2-L0 combinations (target A,
sources B, C). "Strongest" = highest mean PR-AUC at that k among the target-only baselines in the results files
(including TabPFN v2). TRADA meets the criterion when delta >= 0.02 and Holm-adjusted p < 0.05. The registered Holm
families of Gate 0 and K2 are unchanged.
Secondary (separate Holm within the secondary group): TRADA - RF, TRADA - LR, TRADA - ZS on PR-AUC, k in {10, 20, 50, 100}.
Descriptive: TRADA - RF on F1 (threshold at the positive rate of the k samples) when the baseline has an f1 column;
TRADA_BAL (sensitivity).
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


def read(fs):
    return pd.concat([pd.read_csv(f, dtype={"k": str}) for f in fs], ignore_index=True)


def baselines():
    """Long table: setting, target, source, method, k, rep, pr_auc, (f1) - mean over draws for K2."""
    out = []
    for pair, d in G0_DIR.items():
        fs = [f for f in glob.glob(f"{d}/results_gate0_*.csv") if "_tie_" not in f and "tbhtl" not in f]
        r = read(fs)
        r = r[~r.method.astype(str).str.startswith("TBHTL")]
        dom = sorted(set(pair))
        r["source"] = r.target.map({dom[0]: dom[1], dom[1]: dom[0]})
        r["setting"] = "g0"
        out.append(r)
    fs = [f for f in glob.glob("results/k2/results_k2_*.csv") if "shuffled" not in f]
    if fs:
        r = read(fs)
        r = r[(r.level == "L0") & r.source.isin(["B", "C"])]
        r["setting"] = "k2l0"
        out.append(r)
    else:
        print("NOTE: results/k2 not found - K2-L0 skipped")
    b = pd.concat(out, ignore_index=True)
    cols = ["setting", "target", "source", "method", "k", "rep"]
    val = [c for c in ("pr_auc", "f1") if c in b.columns]
    return b.groupby(cols)[val].mean().reset_index()


def main(floor=False):
    fs = sorted(glob.glob("results/tradaboost/results_tradaboost_*.csv"))
    fs = [f for f in fs if ("shuffled" in f) == floor and "zs_check" not in f]
    t = read(fs)
    print("TRADA files:", [f.split("/")[-1] for f in fs])
    if floor:
        g = t.groupby(["setting", "target", "source", "method"]).agg(pr_auc=("pr_auc", "mean"), positive_rate=("pos_rate_test", "mean"))
        print(g.round(3).to_string())
        return
    t = t.groupby(["setting", "target", "source", "method", "k", "rep"])[["pr_auc", "f1"]].mean().reset_index()
    b = baselines()
    allr = pd.concat([b, t], ignore_index=True)
    rows = []
    for (st, tg, sr), g in allr.groupby(["setting", "target", "source"]):
        T = g.set_index(["method", "k", "rep"]).sort_index()
        has_tabpfn = (g.method == "TabPFN").any()
        for k in ["10", "20", "50", "100"]:
            if ("TRADA", k) not in T.index.droplevel("rep"):
                continue
            pr = T.pr_auc.unstack("rep")
            cand = {m: pr.loc[(m, k)].mean() for m in TO if (m, k) in pr.index}
            best = max(cand, key=cand.get)
            zs = pr.loc[("ZS", "zero")] if ("ZS", "zero") in pr.index else None
            tests = [("main", "TRADA - strongest target-only", pr.loc[("TRADA", k)], pr.loc[(best, k)], best),
                     ("sensitivity", "TRADA_BAL - strongest target-only", pr.loc[("TRADA_BAL", k)], pr.loc[(best, k)], best)]
            for m in ("RF", "LR"):
                if (m, k) in pr.index:
                    tests.append(("secondary", f"TRADA - {m}", pr.loc[("TRADA", k)], pr.loc[(m, k)], m))
            if zs is not None:
                tests.append(("secondary", "TRADA - ZS", pr.loc[("TRADA", k)], zs, "ZS"))
            if "f1" in T.columns and ("RF", k) in T.index.droplevel("rep"):
                f1 = T.f1.unstack("rep")
                if f1.loc[("RF", k)].notna().all():
                    tests.append(("descriptive_F1", "F1: TRADA - RF", f1.loc[("TRADA", k)], f1.loc[("RF", k)], "RF"))
            for fam, name, xa, xb, vs in tests:
                d = (xa - xb).dropna()                     # paired over the splits that have both methods
                mean, lo, hi, p = corrected(d)
                rows.append(dict(setting=st, target=tg, source=sr, k=int(k), family=fam, comparison=name, vs=vs,
                                 a=xa[d.index].mean(), b=xb[d.index].mean(), delta=mean, ci_lo=lo, ci_hi=hi, p=p, n=len(d),
                                 has_TabPFN=has_tabpfn))
    D = pd.DataFrame(rows)
    prim = (D.family == "main") & (D.k <= 50)
    D.loc[prim, "p_holm"] = holm(D.loc[prim, "p"].to_numpy())
    D["meets"] = prim & (D.delta >= 0.02) & (D.p_holm < 0.05)
    sec = D.family == "secondary"
    D.loc[sec, "p_holm_secondary"] = holm(D.loc[sec, "p"].to_numpy())
    pd.set_option("display.width", 230); pd.set_option("display.max_rows", 300)
    print(f"MAIN TESTS: {int(prim.sum())} tests (expected 18); tests meeting the criterion: {int(D.meets.sum())}")
    if not D.loc[prim, "has_TabPFN"].all():
        print("NOTE: some combinations have no TabPFN v2 baseline - the conclusion is PRELIMINARY")
    show = ["setting", "target", "source", "k", "comparison", "vs", "a", "b", "delta", "ci_lo", "ci_hi", "p", "p_holm", "meets"]
    print(D.loc[prim, show].round(4).to_string(index=False))
    D.to_csv("results/tradaboost/tradaboost_tests.csv", index=False)
    print("Saved results/tradaboost/tradaboost_tests.csv")


if __name__ == "__main__":
    main("--floor" in sys.argv)

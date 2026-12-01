"""
gate0_tie_neutral.py: sensitivity of Gate 0 to the neutral tie rule (deviation list, entry 10).

    python src/gate0_tie_neutral.py             # reads results/gate0/{AB,AC,AD} and results/gate0_tie_neutral/<pair>
    python src/gate0_tie_neutral.py --check     # check: from the original results it must reproduce the published gate0_tests.csv

For RANKAVG and RANKAVG-RF (the two methods whose choice of w depends on the tie rule), compares two rules:
  "first"   - as reported for Gate 0 (tie -> w = 0, i.e. the source is dropped)
  "neutral" - tie -> w closest to 0.5 (gate0_pair.py --tie neutral)
on the same 30 splits, against the same strongest target-only baseline (including TabPFN v2) and with the same Gate 0
GO criterion (delta >= 0.02 and corrected CI excluding 0, k in {10, 20, 50}), plus the Holm-adjusted p within the family of
8 transfer methods x 3 k of each direction. Every other method is identical under both rules. The registered conclusions
are unchanged: this is a sensitivity analysis.
Writes results/gate0_tie_neutral/gate0_tie_neutral_comparison.csv and gate0_tie_neutral_conclusion.csv.
"""
import glob
import pandas as pd
from gate0_decision import corrected, holm, KS_DECIDE, TR

FOLDERS = {"AB": "results/gate0/AB", "AC": "results/gate0/AC", "AD": "results/gate0/AD"}
TIE_DEP = ["RANKAVG", "RANKAVG_RF"]


def load(folder):
    fs = sorted(glob.glob(f"{folder}/results_gate0_[A-D][A-D]_*.csv"))
    r = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    r = r[~r.method.astype(str).str.startswith("TBHTL")]
    r["k"] = r["k"].astype(str)
    return r


def go_table(r, pair, rule):
    rows = []
    for tgt, rt in r.groupby("target"):
        zs = rt[rt.method == "ZS"].set_index("rep").pr_auc
        for k in KS_DECIDE:
            rk = rt[rt.k == k]
            means = rk[rk.family == "target_only"].groupby("method").pr_auc.mean()
            best = means.idxmax(); base = rk[rk.method == best].set_index("rep").pr_auc
            for m in TR:
                cand = zs if m == "ZS" else rk[rk.method == m].set_index("rep").pr_auc
                if not len(cand):
                    continue
                d = (cand - base).dropna()
                mean, lo, hi, p = corrected(d.to_numpy())
                rows.append(dict(pair=pair, target=tgt, tie_rule=rule, k=int(k), method=m, best_target_only=best,
                                 method_pr=cand.mean(), delta=mean, ci_lo=lo, ci_hi=hi, p_corr=p, n_rep=len(d)))
    T = pd.DataFrame(rows)
    T["p_holm"] = T.groupby("target").p_corr.transform(lambda p: holm(p.to_numpy()))
    T["meets_GO"] = (T.delta >= 0.02) & (T.ci_lo > 0)
    return T


def check():
    """With the original results (rule "first"), the table must equal the published gate0_tests.csv of each pair."""
    cols = ["delta", "ci_lo", "ci_hi", "p_corr", "p_holm"]
    ok = True
    for pair, folder in FOLDERS.items():
        T = go_table(load(folder), pair, "first")
        P = pd.read_csv(f"{folder}/gate0_tests.csv")
        m = T.merge(P, on=["target", "k", "method"], suffixes=("", "_cb"))
        dmax = max((m[c] - m[c + "_cb"]).abs().max() for c in cols)
        same_go = bool((m.meets_GO == m.meets_GO_cb).all()) if "meets_GO_cb" in m else True
        same_best = bool((m.best_target_only == m.best_target_only_cb).all())
        good = len(m) == len(P) == len(T) and dmax < 1e-9 and same_go and same_best
        ok &= good
        print(f"{pair}: {len(m)}/{len(P)} rows matched, max deviation {dmax:.1e}, meets_GO equal: {same_go}, baseline equal: {same_best} -> {'PASS' if good else 'FAIL'}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return ok


def main():
    out = []
    for pair, folder in FOLDERS.items():
        r = load(folder)
        tn = pd.concat([pd.read_csv(f) for f in glob.glob(f"results/gate0_tie_neutral/{pair}/results_gate0_*_tie_neutral.csv")])
        tn["k"] = tn["k"].astype(str)
        r_neu = pd.concat([r[~r.method.isin(TIE_DEP)], tn], ignore_index=True)
        out += [go_table(r, pair, "first"), go_table(r_neu, pair, "neutral")]
    T = pd.concat(out, ignore_index=True)
    S = T[T.method.isin(TIE_DEP)].pivot_table(index=["pair", "target", "method", "k"], columns="tie_rule",
                                              values=["method_pr", "delta", "ci_lo", "ci_hi", "p_holm"]).round(4)
    S.columns = [f"{a}_{b}" for a, b in S.columns]
    S.to_csv("results/gate0_tie_neutral/gate0_tie_neutral_comparison.csv")
    K = T.groupby(["pair", "target", "tie_rule"]).meets_GO.any().unstack("tie_rule").replace({True: "GO", False: "PIVOT"})
    K.to_csv("results/gate0_tie_neutral/gate0_tie_neutral_conclusion.csv")
    pd.set_option("display.width", 220)
    print("Gate 0 conclusions under the two tie rules (Gate 0 GO criterion):"); print(K.to_string())
    print("\nRANKAVG, RANKAVG-RF: delta against the strongest target-only baseline [95% CI]:")
    print(S[["delta_first", "delta_neutral", "ci_lo_neutral", "ci_hi_neutral", "p_holm_neutral"]].to_string())


if __name__ == "__main__":
    import sys
    check() if "--check" in sys.argv else main()

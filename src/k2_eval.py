"""
k2_eval.py: analysis of K2 as pre-registered (prereg/prereg_k2.yaml).

    python src/k2_eval.py results/k2              # run after the amendments (main)
    python src/k2_eval.py results/k2_first_run    # run under the originally registered rule (kept for comparison, deviation list entry 9)

For each (source, schema level, method, k, split): average over the M draws before testing (R = 30 paired differences).
  (1) GO     : each transfer method - the STRONGEST target-only baseline (chosen after seeing the results; including
               XGB_SMALLK and TabPFN v2 when available) at k <= 50: delta >= 0.02 and Holm-adjusted p < 0.05, Holm family =
               all transfer methods x k <= 50 of one (source, level); plus the condition mean delta >= -0.01 at k = 100.
               Without TabPFN v2 the conclusion is "preliminary".
  (2) report : each transfer method - the PRESELECTED target-only baseline (PRESEL).
  (3) RQ6    : TB-HTL v0 - best transfer baseline (TB-HTL variants excluded); TB-HTL - each ablation; - shuffled version.
  (4) H5     : benefit = PR-AUC(method) - PR-AUC(PRESEL) at the same level; differences L0 - L2 (main), L0 - L1_core,
               L1_core - L2 (trend) for TBHTL and RANKAVG_RF at k in {10, 20, 50}; separate Holm for each type.
  (5) Tie rates when choosing w (RANKAVG, RANKAVG_RF) and lambda_s (TBHTL), distribution of w and lambda_s by k;
      F1 and G-Mean descriptive.
CORAL (L0 only, k2_coral.py, deviation list entry 24) does not use target labels, so like ZS: k = "zero", compared at
every k; it belongs to the GO family, the report family and the "best transfer" group of RQ6 at L0 as pre-registered
(transfer_L0_only). Without the CORAL file the results are as before.
95% CI with the Nadeau-Bengio correction (0.25); Holm within each family (source x level x comparison family); MDE (80% power).
"""
import glob, os, sys
import numpy as np
import pandas as pd
from scipy import stats

RATIO = 0.25
KS = ["10", "20", "50", "100"]
TO = ["LR", "RF", "XGB", "XGB_SMALLK", "CAT", "STACK", "LightGBM", "AdaBoost", "TabPFN"]
TR = ["ZS", "CORAL", "STK_LR", "STK_XGB", "OFF_XGB", "DAUME_LR", "RANKAVG", "ANCHOR_LR", "RANKAVG_RF", "TBHTL"]
TB_ABL = ["TBHTL_mC1", "TBHTL_mC2", "TBHTL_mC4", "TBHTL_SHUF"]
ZERO = {"ZS", "CORAL"}                 # methods that do not use target labels: one value for every k


def corrected(d):
    d = np.asarray(d, float); J = len(d); se = np.sqrt(1 / J + RATIO) * d.std(ddof=1)
    t975, t80 = stats.t.ppf(.975, J - 1), stats.t.ppf(.80, J - 1)
    p = 2 * stats.t.sf(abs(d.mean() / se), J - 1) if se > 0 else np.nan
    return d.mean(), d.mean() - t975 * se, d.mean() + t975 * se, p, (t975 + t80) * se


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1, run)
    return adj


def load(folder):
    fs = sorted(glob.glob(f"{folder}/results_k2_*.csv"))
    fs = [f for f in fs if "shuffled" not in f]
    r = pd.concat([pd.read_csv(f, dtype={"k": str}) for f in fs], ignore_index=True)
    r = r.drop_duplicates(subset=["source", "level", "group", "method", "k", "rep", "draw"], keep="last")
    return r


LEVELS = ["L0", "L1", "L1_noAge", "L1_core", "L2"]


def combo_table(r, src, lv):
    """PR-AUC by split (mean over the M draws) for one (source, level) combination."""
    grp = {"L0": f"L0_{src}", "L1_core": "L1"}.get(lv, lv)            # L1_core uses the target-only part of L1
    to = r[(r.group == grp) & r.method.isin(TO + ["PRESEL"])]
    tr = r[(r.source == src) & (r.level == lv) & ~r.method.isin(TO + ["PRESEL"])]
    x = pd.concat([to, tr])
    return x.groupby(["method", "k", "rep"])[["pr_auc", "auc_roc", "brier", "ece", "f1", "gmean"]].mean()


def main(folder):
    r = load(folder)
    for c in ["brier", "ece", "f1", "gmean"]:          # the first run has no F1, G-Mean
        if c not in r:
            r[c] = np.nan
    R = r.rep.nunique(); M = r.draw.nunique()
    combos = sorted({(s, l) for s, l in r[r.method == "ZS"][["source", "level"]].itertuples(index=False)},
                    key=lambda t: (t[0], LEVELS.index(t[1])))
    out, curve_rows = [], []
    for src, lv in combos:
        T = combo_table(r, src, lv)
        pr = T.pr_auc.unstack("rep")
        get = lambda m, k: pr.loc[(m, "zero" if m in ZERO else k)] if (m, "zero" if m in ZERO else k) in pr.index else None
        for k in KS:
            cand = {m: get(m, k).mean() for m in TO if get(m, k) is not None}
            best_to = max(cand, key=cand.get)
            trs = {m: get(m, k).mean() for m in TR if get(m, k) is not None and m != "TBHTL"}
            best_tr = max(trs, key=trs.get)
            fams = [("GO: transfer - strongest target-only", m, best_to) for m in TR] + \
                   [("Report: transfer - preselected target-only", m, "PRESEL") for m in TR] + \
                   [("RQ6: TB-HTL - best transfer", "TBHTL", best_tr)] + \
                   [("RQ6: ablation TB-HTL", "TBHTL", m) for m in TB_ABL + ["ANCHOR_LR"]]
            for fam, a_, b_ in fams:
                xa, xb = get(a_, k), get(b_, k)
                if xa is None or xb is None:
                    continue
                d = (xa - xb).dropna()
                mean, lo, hi, p, mde = corrected(d)
                out.append(dict(source=src, level=lv, k=int(k), family=fam, method=a_, vs=b_, pr_method=xa.mean(), pr_vs=xb.mean(),
                                delta=mean, ci_lo=lo, ci_hi=hi, p_corrected=p, MDE80=mde, half_width=(hi - lo) / 2, n=len(d)))
            for m in TO + ["PRESEL"] + TR + TB_ABL:
                x = get(m, k)
                if x is not None:
                    kk = (m, "zero" if m in ZERO else k)
                    curve_rows.append(dict(source=src, level=lv, k=int(k), method=m, pr_auc=x.mean(),
                                           **{c: T[c].unstack("rep").loc[kk].mean() for c in ["auc_roc", "brier", "ece", "f1", "gmean"]}))
    D = pd.DataFrame(out)
    D["p_holm"] = np.nan
    for _, idx in D.groupby(["source", "level", "family"]).groups.items():
        D.loc[idx, "p_holm"] = holm(D.loc[idx, "p_corrected"].to_numpy())
    # GO: delta >= 0.02 and Holm-adjusted p < 0.05; Holm family = all transfer methods x k <= 50 of one (source, level)
    go = D.family.str.startswith("GO") & (D.k <= 50)
    D["p_holm_GO"] = np.nan
    for _, idx in D[go].groupby(["source", "level"]).groups.items():
        D.loc[idx, "p_holm_GO"] = holm(D.loc[idx, "p_corrected"].to_numpy())
    D["meets_GO_k"] = go & (D.delta >= 0.02) & (D.p_holm_GO < 0.05)
    C = pd.DataFrame(curve_rows)
    D.to_csv(f"{folder}/k2_tests.csv", index=False); C.to_csv(f"{folder}/k2_learning_curve.csv", index=False)

    # GO conclusion by (source, level), including the negative-transfer condition at k = 100
    concl = []
    for (src, lv), g in D[D.family.str.startswith("GO")].groupby(["source", "level"], sort=False):
        ok = []
        for m in TR:
            gm = g[g.method == m]
            hit = gm[(gm.k <= 50) & gm.meets_GO_k]
            neg100 = gm[gm.k == 100].delta
            if len(hit) and (len(neg100) == 0 or neg100.iloc[0] >= -0.01):
                ok.append(f"{m}@k={','.join(map(str, hit.k))}")
        best = g[g.k <= 50].loc[g[g.k <= 50].delta.idxmax()]
        concl.append(dict(source=src, level=lv, conclusion="GO" if ok else "PIVOT", GO_methods="; ".join(ok),
                          status="final" if (r.method == "TabPFN").any() else "preliminary - TabPFN v2 not yet available",
                          best_delta_k50=f"{best.method}@k={best.k}: {best.delta:+.3f} [{best.ci_lo:+.3f}; {best.ci_hi:+.3f}]",
                          MDE80_median=g[g.k <= 50].MDE80.median()))
    K = pd.DataFrame(concl); K.to_csv(f"{folder}/k2_conclusion.csv", index=False)

    # H5 (fixed before running): delta_level = PR-AUC(method) - PR-AUC(PRESEL) at the same level, paired by split;
    # L0 against L2 (main) and L0 - L1_core - L2 (trend, same shared concept set); Holm per comparison type
    h5 = []
    have = {c for c in combos}
    for src in sorted({c[0] for c in combos}):
        for meth in ["TBHTL", "RANKAVG_RF"]:
            for k in ["10", "20", "50"]:
                for a_, b_ in [("L0", "L2"), ("L0", "L1_core"), ("L1_core", "L2")]:
                    if (src, a_) not in have or (src, b_) not in have:
                        continue
                    da = combo_table(r, src, a_).pr_auc.unstack("rep")
                    db = combo_table(r, src, b_).pr_auc.unstack("rep")
                    d = ((da.loc[(meth, k)] - da.loc[("PRESEL", k)]) - (db.loc[(meth, k)] - db.loc[("PRESEL", k)])).dropna()
                    mean, lo, hi, p, mde = corrected(d)
                    h5.append(dict(source=src, method=meth, k=int(k), comparison=f"{a_} - {b_}", delta_benefit=mean,
                                   ci_lo=lo, ci_hi=hi, p_corrected=p, MDE80=mde, n=len(d)))
    if h5:
        H = pd.DataFrame(h5)                                   # separate Holm for each comparison type; L0 - L2 is the main test
        H["p_holm"] = H.groupby("comparison").p_corrected.transform(lambda p: holm(p.to_numpy()))
        H["supports_H5"] = (H.comparison == "L0 - L2") & (H.delta_benefit > 0) & (H.p_holm < 0.05)
        H.to_csv(f"{folder}/k2_h5.csv", index=False)
        print("\nH5 - difference in benefit between schema levels:"); print(H.round(3).to_string(index=False))

    # lambda* of TB-HTL by k and the choices of PRESEL
    lam = r[r.method == "TBHTL"].groupby(["source", "level", "k"]).lam.median().unstack("k")[KS]
    lam.to_csv(f"{folder}/k2_tbhtl_lambda.csv")
    pres = r[r.method == "PRESEL"].groupby(["group", "k"]).chosen.agg(lambda s: s.value_counts().head(3).to_dict())
    pres.to_csv(f"{folder}/k2_presel_choice.csv")

    # (5) Tie rule: tie rates and distribution of the chosen values by k
    ties = None
    if "n_ties" in r:
        x = r[r.method.isin(["RANKAVG", "RANKAVG_RF", "TBHTL"]) & (r.k != "zero")].copy()
        x["param"] = np.where(x.method == "TBHTL", x.lam, x.w)
        x["tie"] = x.n_ties > 1
        ties = x.groupby(["source", "level", "method", "k"]).agg(n=("rep", "size"), tie_rate=("tie", "mean"),
                                                                  median=("param", "median")).reset_index()
        dist = x.groupby(["source", "level", "method", "k"]).param.value_counts(normalize=True).unstack(fill_value=0)
        dist.columns = [f"share_{c:g}" for c in dist.columns]
        ties = ties.merge(dist.reset_index(), on=["source", "level", "method", "k"])
        ties["k"] = ties.k.astype(int); ties = ties.sort_values(["source", "level", "method", "k"])
        ties.to_csv(f"{folder}/k2_ties.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(f"R = {R} splits, M = {M} draws; combinations: {combos}\n")
    print(K.to_string(index=False))
    print("\nMean PR-AUC:")
    show = C.pivot_table(index=["source", "level", "method"], columns="k", values="pr_auc", sort=False)
    print(show.round(3).to_string())
    print("\nMedian lambda* of TB-HTL:"); print(lam.to_string())
    print("\nPRESEL choices:"); print(pres.to_string())
    if ties is not None:
        print("\nTie rate when choosing w, lambda_s:"); print(ties.pivot_table(index=["source", "level", "method"], columns="k", values="tie_rate", sort=False).round(2).to_string())

    print("\nSaved:", ", ".join(sorted(os.path.basename(f) for f in glob.glob(f"{folder}/k2_*"))))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/k2")

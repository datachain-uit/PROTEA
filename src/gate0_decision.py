"""
gate0_decision.py: aggregate the Gate 0 runs of one pair and apply the Gate 0 GO/PIVOT rule.

Rule (fixed before the first Gate 0 run):
  GO    if at least one simple transfer baseline beats the STRONGEST TARGET-ONLY baseline at the same k (including
        TabPFN v2) at some k <= 50, with a PR-AUC difference >= 0.02 and a 95% CI (Nadeau-Bengio corrected) excluding 0;
  PIVOT otherwise.
The strongest target-only baseline is chosen by mean PR-AUC at each k (after seeing the test results, which favours the
baseline and makes GO conservative). Paired tests over splits; besides the corrected CI, the Holm-adjusted p over all
(transfer method x k <= 50) comparisons of one direction is reported (reporting only).

    python src/gate0_decision.py results/gate0/AB          # reads every results_gate0_XY_*.csv in the folder
    python src/gate0_decision.py results/gate0/AC AC

Outputs in the folder: gate0_learning_curve_table.csv, gate0_tests.csv, gate0_conclusion.txt,
gate0_same_family.csv, gate0_shuffled_source_control.csv.
"""
import glob, sys
import numpy as np
import pandas as pd
from scipy import stats

RATIO = 0.25
KS_DECIDE = ["10", "20", "50"]
K_ORDER = ["10", "20", "50", "100", "200", "500", "full"]
TO = ["LR", "RF", "XGB", "CAT", "STACK", "TabPFN"]
TR = ["ZS", "STK_LR", "STK_XGB", "OFF_XGB", "DAUME_LR", "RANKAVG", "ANCHOR_LR", "RANKAVG_RF"]
CTRL = ["ZS", "STK_LR", "RANKAVG", "ANCHOR_LR", "RANKAVG_RF"]
DIR = {"A": "B->A (target IBM, attrition label)", "B": "A->B (target Job Change, intention label)"}


def corrected(d, ratio=RATIO):
    """Nadeau-Bengio corrected paired t test over the J splits: returns mean, CI 95% lower, upper, two-sided p."""
    d = np.asarray(d, float); J = len(d); sd = np.std(d, ddof=1)
    se = np.sqrt((1 / J + ratio)) * sd
    t = d.mean() / se if se > 0 else np.inf
    h = stats.t.ppf(0.975, J - 1) * se
    return d.mean(), d.mean() - h, d.mean() + h, 2 * stats.t.sf(abs(t), J - 1)


def holm(p):
    """Holm step-down adjusted p values."""
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1, run)
    return adj


TGTS = ["A", "B"]


def set_pair(pair):
    """Set the transfer-direction names for a pair other than AB (read from pairs.py)."""
    global TGTS, DIR
    if pair in (None, "AB"):
        return
    from pairs import PAIRS, SHORT
    d1, d2 = PAIRS[pair]["domains"]
    TGTS = [d1, d2]
    DIR = {d1: f"{d2}->{d1} (target {SHORT[d1]})", d2: f"{d1}->{d2} (target {SHORT[d2]})"}


def main(folder):
    files = sorted(glob.glob(f"{folder}/results_gate0_[A-D][A-D]_*.csv"))
    r = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    r = r[~r.method.astype(str).str.startswith("TBHTL")]      # TB-HTL is evaluated in K2, not in Gate 0
    r["k"] = r["k"].astype(str)
    has_tabpfn = (r.method == "TabPFN").any()
    print("Read:", [f.split("/")[-1] for f in files], "| has TabPFN v2:", has_tabpfn)

    # learning-curve table: mean PR-AUC (AUC-ROC)
    curve = r.groupby(["target", "method", "k"])[["pr_auc", "auc_roc"]].mean().reset_index()
    curve.to_csv(f"{folder}/gate0_learning_curve_table.csv", index=False)

    rows = []
    for tgt in TGTS:
        rt = r[r.target == tgt]
        zs = rt[rt.method == "ZS"].set_index("rep").pr_auc
        for k in KS_DECIDE:
            rk = rt[rt.k == k]
            means = rk[rk.family == "target_only"].groupby("method").pr_auc.mean()
            best = means.idxmax()
            base = rk[rk.method == best].set_index("rep").pr_auc
            for m in TR:
                cand = zs if m == "ZS" else rk[rk.method == m].set_index("rep").pr_auc
                if not len(cand):
                    continue
                d = (cand - base).dropna()
                mean, lo, hi, p = corrected(d.to_numpy())
                rows.append(dict(target=tgt, k=int(k), method=m, best_target_only=best, base_pr=base.mean(), method_pr=cand.mean(),
                                 delta=mean, ci_lo=lo, ci_hi=hi, p_corr=p, n_rep=len(d), pos_rate=rk.pos_rate_test.mean()))
    T = pd.DataFrame(rows)
    for tgt, g in T.groupby("target"):
        T.loc[g.index, "p_holm"] = holm(g.p_corr.to_numpy())
    T["meets_GO"] = (T.delta >= 0.02) & (T.ci_lo > 0)
    T.to_csv(f"{folder}/gate0_tests.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nMean PR-AUC by k (columns), target-only and transfer:")
    for tgt in TGTS:
        piv = curve[curve.target == tgt].pivot(index="method", columns="k", values="pr_auc")
        piv = piv[[c for c in ["zero"] + K_ORDER if c in piv.columns]].reindex([m for m in TO + TR if m in piv.index])
        print(f"\nTarget {tgt} - {DIR[tgt]}; test positive rate = {r[r.target == tgt].pos_rate_test.mean():.3f}")
        print(piv.round(3).to_string())
    print("\nAgainst the strongest target-only baseline at the same k (delta PR-AUC, corrected 95% CI):")
    print(T[["target", "k", "method", "best_target_only", "base_pr", "method_pr", "delta", "ci_lo", "ci_hi", "p_corr", "p_holm", "meets_GO"]]
          .round(4).to_string(index=False))

    verdict = {}
    for tgt in TGTS:
        g = T[(T.target == tgt) & T.meets_GO]
        verdict[tgt] = "GO" if len(g) else "PIVOT"
        print(f"\nCONCLUSION direction {DIR[tgt]}: {verdict[tgt]}" +
              (f" - met at: {', '.join(f'{x.method}@k={x.k} (delta={x.delta:+.3f})' for x in g.itertuples())}" if len(g) else ""))
    if not has_tabpfn:
        print("\nNOTE: TabPFN v2 not available -> PRELIMINARY conclusion. A PIVOT cannot become GO with TabPFN "
              "(it only strengthens the baseline); a GO must be confirmed with TabPFN.")
    open(f"{folder}/gate0_conclusion.txt", "w").write(
        "\n".join(f"{t}: {v}" for t, v in verdict.items()) + f"\nhas_TabPFN: {has_tabpfn}\n")

    # ---------------- secondary analysis: does transfer help THE SAME model family (every k)
    pairs = [("STK_LR", "LR"), ("DAUME_LR", "LR"), ("STK_XGB", "XGB"), ("OFF_XGB", "XGB")]
    rows2 = []
    for tgt in TGTS:
        for k in K_ORDER:
            rk = r[(r.target == tgt) & (r.k == k)]
            for m, b in pairs:
                a_, b_ = rk[rk.method == m].set_index("rep").pr_auc, rk[rk.method == b].set_index("rep").pr_auc
                if len(a_) and len(b_):
                    mean, lo, hi, p = corrected((a_ - b_).dropna().to_numpy())
                    rows2.append(dict(target=tgt, k=k, method=m, vs=b, delta=mean, ci_lo=lo, ci_hi=hi, p_corr=p))
    S2 = pd.DataFrame(rows2); S2.to_csv(f"{folder}/gate0_same_family.csv", index=False)
    print("\nSecondary analysis - transfer against the SAME target-only model (delta PR-AUC):")
    print(S2.pivot_table(index=["target", "method", "vs"], columns="k", values="delta")[K_ORDER].round(3).to_string())

    # ---------------- control: real source minus source with shuffled labels
    if (r.family == "control").any():
        rows3 = []
        for tgt in TGTS:
            for m in CTRL:
                for k in (["zero"] if m == "ZS" else K_ORDER):
                    rk = r[(r.target == tgt) & (r.k == k)]
                    a_, b_ = rk[rk.method == m].set_index("rep").pr_auc, rk[rk.method == m + "_SHUF"].set_index("rep").pr_auc
                    if len(a_) and len(b_):
                        mean, lo, hi, p = corrected((a_ - b_).dropna().to_numpy())
                        rows3.append(dict(target=tgt, method=m, k=k, real=a_.mean(), shuffled=b_.mean(), delta=mean, ci_lo=lo, ci_hi=hi, p_corr=p))
        S3 = pd.DataFrame(rows3); S3.to_csv(f"{folder}/gate0_shuffled_source_control.csv", index=False)
        print("\nControl - real source minus shuffled-label source (delta PR-AUC; > 0 means the source carries information):")
        print(S3.pivot_table(index=["target", "method"], columns="k", values="delta")[[c for c in ["zero"] + K_ORDER if c in set(S3.k)]].round(3).to_string())
    print("\nSaved: gate0_learning_curve_table.csv, gate0_tests.csv, gate0_conclusion.txt, gate0_same_family.csv, "
          "gate0_shuffled_source_control.csv")


if __name__ == "__main__":
    set_pair(sys.argv[2] if len(sys.argv) > 2 else None)
    main(sys.argv[1] if len(sys.argv) > 1 else "results/gate0/AB")

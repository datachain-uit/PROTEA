"""
gate0_mde.py: MDE table of Gate 0, recomputed from the per-split results.

    python src/gate0_mde.py --out results/gate0_summary

For each direction (target, source) and k in {10, 20, 50}: strongest target-only baseline (as in the GO criterion), each
transfer method m -> paired difference d_r = PR-AUC(m) - PR-AUC(baseline) over R = 30 splits.
  Corrected SE (Nadeau-Bengio)         = sqrt(1/R + n_test/n_train) * sd(d)
  Half-width of the 95% CI             = t(0.975; R-1) * SE
  MDE (alpha = 0.05 two-sided, 80% power) = [t(0.975; R-1) + t(0.80; R-1)] * SE
  Smallest delta reaching GO with 80% power = max(0.02; MDE)     (GO needs delta >= 0.02 and a CI excluding 0)
Reported for the comparison "best transfer - strongest target-only" and as the median over the 8 transfer methods.
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from scipy import stats

RATIO = 0.25
TO = ["LR", "RF", "XGB", "CAT", "STACK", "TabPFN"]
TR = ["ZS", "STK_LR", "STK_XGB", "OFF_XGB", "DAUME_LR", "RANKAVG", "ANCHOR_LR", "RANKAVG_RF"]
DIRS = [("results/gate0/AB", "A", "B->A", "AB"), ("results/gate0/AB", "B", "A->B", "AB"), ("results/gate0/AC", "A", "C->A", "AC"),
        ("results/gate0/AC", "C", "A->C", "AC"), ("results/gate0/AD", "A", "D->A", "AD (exploratory)"),
        ("results/gate0/AD", "D", "A->D", "AD (exploratory)")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/gate0_summary"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for folder, tgt, direction, pair in DIRS:
        r = pd.concat([pd.read_csv(f, dtype={"k": str}) for f in glob.glob(f"{folder}/results_gate0_*.csv")], ignore_index=True)
        r = r[(r.target == tgt) & ~r.method.str.startswith("TBHTL")]
        R = r.rep.nunique()
        t975, t80 = stats.t.ppf(.975, R - 1), stats.t.ppf(.80, R - 1)
        for k in ["10", "20", "50"]:
            g = r[r.k.isin([k, "zero"])]
            curve = g.groupby(["method", "k"]).pr_auc.mean()
            base_m = max([m for m in TO if (m, k) in curve.index], key=lambda m: curve[(m, k)])
            base = g[(g.method == base_m) & (g.k == k)].set_index("rep").pr_auc
            per = []
            for m in TR:
                kk = "zero" if m == "ZS" else k
                x = g[(g.method == m) & (g.k == kk)].set_index("rep").pr_auc
                if not len(x):
                    continue
                d = (x - base).dropna()
                se = np.sqrt(1 / len(d) + RATIO) * d.std(ddof=1)
                per.append(dict(method=m, delta=d.mean(), se=se, half=t975 * se, mde=(t975 + t80) * se))
            P = pd.DataFrame(per)
            best = P.loc[P.delta.idxmax()]
            rows.append(dict(pair=pair, direction=direction, k=int(k), target_baseline=base_m, pr_baseline=base.mean(),
                             best_transfer=best.method, best_delta=best.delta,
                             CI_half_width=best.half, MDE80=best.mde, MDE80_median_8_methods=P.mde.median(),
                             delta_needed_GO_80=max(0.02, best.mde), R=R))
    T = pd.DataFrame(rows)
    T.to_csv(f"{a.out}/gate0_mde.csv", index=False)
    pd.set_option("display.width", 220)
    print(T.round(3).to_string(index=False))
    print(f"\nCI half-width (best transfer): median {T.CI_half_width.median():.3f}; "
          f"min {T.CI_half_width.min():.3f}; max {T.CI_half_width.max():.3f}; cells < 0.02: {(T.CI_half_width < .02).sum()}/{len(T)}")
    print(f"MDE80 (best transfer): median {T.MDE80.median():.3f}; AB + AC only: {T[~T.pair.str.startswith('AD')].MDE80.median():.3f}")
    # compact table: direction x k
    W = T.pivot_table(index=["pair", "direction"], columns="k", values="MDE80", sort=False)
    W.to_csv(f"{a.out}/gate0_mde_table.csv")
    print("\nMDE80 by direction x k:"); print(W.round(3).to_string())


if __name__ == "__main__":
    main()

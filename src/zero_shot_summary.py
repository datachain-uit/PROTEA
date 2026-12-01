"""
zero_shot_summary.py: tests of the zero-label (RQ1) experiment for one pair: in-domain versus cross-domain on the shared
concepts, for each encoding (std = source scale, rank = C1 alignment) and model.

    python src/zero_shot_summary.py --pair AB results/zero_shot_AB/results_zero_shot_AB_*.csv --out results/zero_shot_AB/zero_shot
    python src/zero_shot_summary.py --pair AC results/zero_shot_AC/results_zero_shot_AC_*.csv --out results/zero_shot_AC/zero_shot

CPU and TabPFN v2 results can be combined (same splits). Paired differences cross - in over the splits; corrected
resampled t test (Nadeau & Bengio, 2003), test/train ratio 0.25; Holm within each (encoding x metric).
ratio_above_chance = (AUC_cross - 0.5) / (AUC_in - 0.5) is the RQ1 ratio reported in the paper (registered threshold 0.8).
Writes <out>_tests.csv.
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from scipy import stats

from pairs import PAIRS

RATIO = 0.25
ORDER = ["LR", "RF", "RF_leaf50", "XGB", "TabPFN"]


def corrected(d, ratio=RATIO):
    d = np.asarray(d, float); J = len(d); se = np.sqrt((1 / J + ratio) * np.var(d, ddof=1))
    t = d.mean() / se if se > 0 else np.inf; h = stats.t.ppf(0.975, J - 1) * se
    return d.mean(), d.mean() - h, d.mean() + h, 2 * stats.t.sf(abs(t), J - 1)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    P = PAIRS[a.pair]; d1, d2 = P["domains"]; main_set = P["main"]
    files = [f for pat in a.files for f in glob.glob(pat)]
    r = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    r["model"] = r["model"].replace({"rule_neg_experience": "rule"})
    r = r.drop_duplicates(subset=["target", "setting", "features", "encoding", "model", "rep"], keep="last")
    models = [m for m in ORDER if m in set(r.model)]
    out = a.out or os.path.join(os.path.dirname(files[0]), "zero_shot")
    sel = lambda tgt, setting, feats, enc, m: r[(r.target == tgt) & (r.setting == setting) & (r.features == feats) &
                                               (r.encoding == enc) & (r.model == m)].sort_values("rep")
    tests = []
    for enc in ["std", "rank"]:
        for m in models:
            for tgt, src in [(d1, d2), (d2, d1)]:
                ins, xs = sel(tgt, "in", main_set, enc, m), sel(tgt, f"{src}->{tgt}", main_set, enc, m)
                if not len(ins) or not len(xs):
                    continue
                for met in ["auc_roc", "pr_auc"]:
                    d = xs[met].to_numpy() - ins[met].to_numpy()
                    mean, lo, hi, p = corrected(d)
                    tests.append(dict(encoding=enc, model=m, direction=f"{src}->{tgt}", metric=met, in_mean=ins[met].mean(),
                                      cross_mean=xs[met].mean(), delta=mean, ci_lo=lo, ci_hi=hi, p_corrected=p,
                                      ratio_cross_in=xs[met].mean() / ins[met].mean(),
                                      ratio_above_chance=(xs[met].mean() - .5) / (ins[met].mean() - .5) if met == "auc_roc" else np.nan))
    T = pd.DataFrame(tests)
    for _, g in T.groupby(["encoding", "metric"]):
        T.loc[g.index, "p_holm"] = holm(g.p_corrected.to_numpy())
    T.to_csv(out + "_tests.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("Read:", [os.path.basename(f) for f in files], "| models:", models)
    print(T[T.metric == "auc_roc"][["encoding", "model", "direction", "in_mean", "cross_mean", "delta", "ci_lo", "ci_hi",
                                    "p_corrected", "p_holm", "ratio_cross_in", "ratio_above_chance"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

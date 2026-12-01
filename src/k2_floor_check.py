"""
k2_floor_check.py: summary of the K2 floor check (shuffled target labels).

    python src/k2_floor_check.py results/k2

Reads results_k2_*_shuffled_target.csv. With both the test labels and the k-sample labels permuted, every method must give
a PR-AUC close to the positive rate of the test set and an AUC-ROC close to 0.5. With a test set of 294 rows and 47 positives,
the expected PR-AUC of random scores is about 0.174 (simulated), slightly above the positive rate 0.161.
Writes k2_floor_check.csv (per method) and prints a summary.
"""
import glob, sys
import numpy as np
import pandas as pd

folder = sys.argv[1] if len(sys.argv) > 1 else "results/k2"
fs = sorted(glob.glob(f"{folder}/results_k2_*_shuffled_target*.csv"))
r = pd.concat([pd.read_csv(f, dtype={"k": str}) for f in fs], ignore_index=True)
# positive rate of the test set (IBM labels 0.161; shuffling keeps the number of positives)
pos = 237 / 1470
by_m = r.groupby("method").agg(n=("pr_auc", "size"), pr_auc=("pr_auc", "mean"), pr_auc_max=("pr_auc", "max"),
                               auc_roc=("auc_roc", "mean")).sort_values("pr_auc", ascending=False)
by_mk = r[r.k != "zero"].groupby(["method", "k"]).pr_auc.mean().unstack("k")
by_m.to_csv(f"{folder}/k2_floor_check.csv")
pd.set_option("display.width", 200)
print(f"{len(fs)} files, {len(r)} rows; splits {sorted(map(int, r.rep.unique()))}, draws {sorted(map(int, r.draw.unique()))}; "
      f"test positive rate ~ {pos:.3f}")
print(f"Mean PR-AUC by method: {by_m.pr_auc.min():.3f} - {by_m.pr_auc.max():.3f}; "
      f"mean AUC-ROC: {by_m.auc_roc.min():.3f} - {by_m.auc_roc.max():.3f}")
print(by_m.round(3).to_string())
print("\nPR-AUC by source and schema level:")
print(r.groupby(["source", "level"]).pr_auc.mean().round(3).to_string())
print("\nPR-AUC by k (mean over sources, levels, splits and draws):")
print(by_mk.round(3).to_string())

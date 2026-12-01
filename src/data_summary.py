"""
data_summary.py: per-domain overview and direction of each shared concept (Table 2 of the paper).

    python src/data_summary.py --data A=data/WA_Fn-UseC_-HR-Employee-Attrition.csv B=data/aug_train.csv \
        C=data/HR_comma_sep.csv D=data/turnover.csv --out results/data_summary

domain_overview.csv: rows before and after de-duplication (hr_data.py, pairs.py), removed exact duplicates, removed
  repeated records of the same person (Babushkin), groups with conflicting labels, columns, positives, positive rate.
concept_direction.csv: for each pair and each concept of its main shared set, on the training part of split 0 of each
  domain (splits_gate0.make_splits, R = 1): Spearman correlation with the label, its p value and the univariate AUC;
  same_direction = 1 when both domains have the same sign of the Spearman correlation (empty when undefined).
Descriptive only; no model is fitted.
"""
import argparse, os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from pairs import LOADERS, PAIRS, SHORT, concepts, parse_data_args
from splits_gate0 import make_splits


def direction(pair, dom, cset, D, train):
    X, y, _ = D[dom]
    K = concepts(pair, dom, X, cset).iloc[train[dom]]
    yy = y[train[dom]]
    out = []
    for c in K.columns:
        v = K[c].astype(float)
        ok = v.notna().to_numpy()
        if ok.sum() < 30 or v[ok].nunique() < 2:
            out.append({"concept": c, "spearman": np.nan, "p_value": np.nan, "univariate_auc": np.nan})
            continue
        rho, pv = stats.spearmanr(v[ok], yy[ok])
        out.append({"concept": c, "spearman": rho, "p_value": pv, "univariate_auc": roc_auc_score(yy[ok], v[ok])})
    return pd.DataFrame(out).set_index("concept")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default="results/data_summary")
    a = ap.parse_args()
    paths = parse_data_args(a.data)
    doms = [d for d in "ABCD" if d in paths]
    D = {d: LOADERS[d](paths[d]) for d in doms}
    os.makedirs(a.out, exist_ok=True)

    rows = []
    for d in doms:
        X, y, info = D[d]
        rows.append({"domain": d, "dataset": SHORT[d], "rows_raw": info.get("rows_raw", info["rows"]),
                     "exact_duplicates_removed": info.get("dup_removed", 0),
                     "same_person_duplicates_removed": info.get("person_dup_removed", 0),
                     "conflicting_label_groups": info.get("conflict_groups", 0), "rows_kept": info["rows"],
                     "n_columns": X.shape[1], "positives": info["pos"], "positive_rate": round(info["pos"] / info["rows"], 4)})
    O = pd.DataFrame(rows).set_index("domain")
    O.to_csv(os.path.join(a.out, "domain_overview.csv"))

    train = {d: np.array(make_splits(D[d][1], ks=(10,), R=1, test_size=0.2)[0]["train"]) for d in doms}
    tabs = {}
    for p, cfg in {k: v for k, v in PAIRS.items() if set(v["domains"]) <= set(doms)}.items():
        d1, d2 = cfg["domains"]
        t = pd.concat([direction(p, d1, cfg["main"], D, train).add_prefix(f"{d1}_"),
                       direction(p, d2, cfg["main"], D, train).add_prefix(f"{d2}_")], axis=1)
        s1, s2 = np.sign(t[f"{d1}_spearman"]), np.sign(t[f"{d2}_spearman"])
        undefined = t[[f"{d1}_spearman", f"{d2}_spearman"]].isna().any(axis=1)
        t["same_direction"] = np.where(undefined, np.nan, (s1 == s2).astype(float))
        tabs[p] = t
    C = pd.concat(tabs, names=["pair"])
    C.to_csv(os.path.join(a.out, "concept_direction.csv"))
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(O.to_string()); print(); print(C.round(3).to_string())


if __name__ == "__main__":
    main()

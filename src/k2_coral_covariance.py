"""
k2_coral_covariance.py: split the covariance distance that CORAL aligns at K2-L0 into a diagonal part (variance
differences) and an off-diagonal part (correlation differences).

Uses no labels (features only). Descriptive, no tests. For each source (B, C) and each K2 split r:
    D_S = shared L0 concepts of the source after C1; D_T = shared L0 concepts of IBM after C1 fitted on the training part
    of the split (identical to k2_coral.py); C_S = cov(D_S) + I, C_T = cov(D_T[train]) + I; Delta = C_S - C_T
    total = ||Delta||_F; diagonal = ||diag(Delta)||; off-diagonal = ||Delta - diag(Delta)||_F;
    diagonal share = ||diag(Delta)||^2 / ||Delta||_F^2; plus the variance of each concept after C1 in both domains
    (diagonal of cov, with I subtracted).
Check (stops if the deviation is >= 1e-9): the mean ||Delta||_F must equal column cov_gap of
results/k2/results_k2_1035e677_CORAL.csv (3.51; 21.31).

    python src/k2_coral_covariance.py --data A=... B=... C=...

Writes results/k2_coral/coral_covariance_split.csv (per split), coral_covariance_split_summary.csv, concept_variance.csv
and config_coral_covariance_split.json (Git state, environment).
"""
import argparse, hashlib, json, os, time
import numpy as np
import pandas as pd

from k2_run import KN, PAIR_OF, PRE
from zero_shot_pair import Enc
from pairs import LOADERS, PAIRS, concepts, parse_data_args
from env_info import environment_info, git_state, sha256_lf

OUT = "results/k2_coral"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--R", type=int, default=PRE["repeats"])
    a = ap.parse_args()
    paths = parse_data_args(a.data)
    sp_txt = open(PRE["splits_file"]).read()
    assert hashlib.sha256(sp_txt.encode()).hexdigest() == PRE["splits_sha256"], "split file differs from the pre-registration"
    SP = json.loads(sp_txt)[:a.R]
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(R=a.R, splits_file=PRE["splits_file"], splits_sha256=PRE["splits_sha256"], code_sha256_lf=sha256_lf(__file__),
                   **git_state(), **environment_info(), started=time.strftime("%Y-%m-%d %H:%M:%S %z")),
              open(f"{OUT}/config_coral_covariance_split.json", "w"), indent=1, ensure_ascii=False)
    XA = LOADERS["A"](paths["A"])[0]
    rows, var_rows = [], []
    for s in ("B", "C"):
        pair = PAIR_OF[s]; P = PAIRS[pair]
        Xs = LOADERS[s](paths[s])[0]
        Cs_, Ct_ = concepts(pair, s, Xs, P["main"]), concepts(pair, "A", XA, P["main"])
        assert sorted(Cs_.columns) == sorted(KN["sources"][s]["L0"]["shared_concepts"])
        cols = list(Cs_.columns)
        enc_s = Enc("rank", P["binary"]); Zs = enc_s.fit_source(Cs_)
        order = [c for c in cols if c not in P["binary"]] + [c for c in cols if c in P["binary"]]   # column order of the ColumnTransformer
        d = Zs.shape[1]
        Cs = np.cov(Zs, rowvar=False) + np.eye(d)
        for r, sp in enumerate(SP):
            tr = np.array(sp["train"])
            enc_t = Enc("rank", P["binary"]); enc_t.fit_source(Ct_.iloc[tr])
            Zt = enc_t.src.transform(Ct_)[tr]
            Ct = np.cov(Zt, rowvar=False) + np.eye(d)
            D = Cs - Ct; dg = np.diag(D)
            tot = np.linalg.norm(D); dia = np.linalg.norm(dg); off = np.linalg.norm(D - np.diag(dg))
            rows.append(dict(source=s, rep=r, total=tot, diagonal=dia, off_diagonal=off, diagonal_share=dia ** 2 / tot ** 2))
            for j, c in enumerate(order):
                var_rows.append(dict(source=s, rep=r, concept=c, source_variance_after_C1=Cs[j, j] - 1, ibm_variance_after_C1=Ct[j, j] - 1))
    R_ = pd.DataFrame(rows); V = pd.DataFrame(var_rows)
    R_.to_csv(f"{OUT}/coral_covariance_split.csv", index=False)
    T = R_.groupby("source")[["total", "diagonal", "off_diagonal", "diagonal_share"]].mean()
    T.to_csv(f"{OUT}/coral_covariance_split_summary.csv")
    V.groupby(["source", "concept"])[["source_variance_after_C1", "ibm_variance_after_C1"]].mean().to_csv(f"{OUT}/concept_variance.csv")
    cg = pd.read_csv("results/k2/results_k2_1035e677_CORAL.csv").groupby("source").cov_gap.mean()
    dev = (T.total - cg).abs().max()
    print(T.round(4).to_string()); print("Check against the CORAL cov_gap:", dev)
    assert dev < 1e-9, "total differs from the CORAL cov_gap"


if __name__ == "__main__":
    main()

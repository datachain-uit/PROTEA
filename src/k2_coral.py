"""
k2_coral.py: CORAL at level L0 of K2 (prereg/prereg_k2.yaml: methods.transfer_L0_only = [CORAL]; implementation
details fixed in the deviation list, entry 24, before running).

CORAL (Sun, Feng, Saenko, AAAI 2016, "Return of frustratingly easy domain adaptation"), exactly Algorithm 1 of the paper:
    C_S = cov(D_S) + I,  C_T = cov(D_T) + I
    D_S* = D_S * C_S^(-1/2) * C_T^(1/2)        (whiten the source, then re-colour with the target covariance)
    train the classifier on (D_S*, y_S), score D_T directly.
Here:
    D_S = shared L0 concepts of the source after C1 (identical to the ZS input in k2_run.py);
    D_T = shared L0 concepts of IBM after C1, target-side C1 fitted on the whole training part of the split (no labels);
    C_T estimated on the training part of the split (no test rows, no target labels);
    classifier = logistic regression with parameters G0["LR"], as ZS.
CORAL does not use target labels and so does not depend on k: recorded with k = "zero" like ZS and compared at every k in k2_eval.py.

    python src/k2_coral.py --data A=... B=... C=... --check
        pipeline check: with both alignment matrices replaced by the identity, the scores must equal the published ZS in
        results/k2 for 60/60 values (2 sources x 30 splits), deviation < 1e-12. Writes results/k2_coral/zs_check.csv
    python src/k2_coral.py --data ... --shuffle-target    # floor check: permuted test labels (seed 12345 + r as in k2_run.py)
    python src/k2_coral.py --data ...                     # main run -> results/k2/results_k2_<tag>_CORAL.csv

Every run records git_head, git_dirty, the code hash, the split file and the start time in a configuration file next to the results.
"""
import argparse, glob, hashlib, json, os, subprocess, time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from k2_run import KN, PAIR_OF, PRE, SIGMOID, brier_ece
from gate0_pair import CFG as G0
from zero_shot_pair import Enc
from pairs import LOADERS, PAIRS, concepts, parse_data_args


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
        return dict(git_head=head or None, git_dirty=bool(st.stdout.strip()), git_status=st.stdout.strip())
    except Exception:
        return dict(git_head=None, git_dirty=None, git_status=None)


def mat_pow(C, p):
    """C^p for a symmetric positive definite matrix (eigendecomposition)."""
    w, V = np.linalg.eigh(C)
    return (V * w ** p) @ V.T


def coral_matrix(Zs, Zt_pool, eps=1.0):
    """A = C_S^(-1/2) * C_T^(1/2), with C = cov + eps * I (eps = 1 as in the original paper)."""
    d = Zs.shape[1]
    Cs = np.cov(Zs, rowvar=False) + eps * np.eye(d)
    Ct = np.cov(Zt_pool, rowvar=False) + eps * np.eye(d)
    return mat_pow(Cs, -0.5) @ mat_pow(Ct, 0.5), np.linalg.norm(Cs - Ct)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--R", type=int, default=PRE["repeats"])
    ap.add_argument("--sources", nargs="*", default=["B", "C"])
    ap.add_argument("--check", action="store_true", help="alignment = identity; scores must equal ZS of results/k2")
    ap.add_argument("--shuffle-target", action="store_true", help="floor check: permute the test labels (seed 12345 + r)")
    a = ap.parse_args()
    assert not (a.check and a.shuffle_target)
    paths = parse_data_args(a.data)
    sp_txt = open(PRE["splits_file"]).read()
    assert hashlib.sha256(sp_txt.encode()).hexdigest() == PRE["splits_sha256"], "split file differs from the pre-registration"
    SP = json.loads(sp_txt)[:a.R]
    mode = "zs_check" if a.check else ("shuffled_target" if a.shuffle_target else "main")
    out_dir = "results/k2" if mode == "main" else "results/k2_coral"
    os.makedirs(out_dir, exist_ok=True)
    cfg = dict(prereg=PRE["frozen_commit"], method="CORAL", level="L0", eps=1.0, R=a.R, sources=a.sources, mode=mode)
    tag = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
    meta = dict(cfg, cfg=tag, splits_file=PRE["splits_file"], splits_sha256=PRE["splits_sha256"],
                prereg_file_sha256=hashlib.sha256(open("prereg/prereg_k2.yaml", "rb").read()).hexdigest(),
                code_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), **git_state(),
                started=time.strftime("%Y-%m-%d %H:%M:%S %z"))
    sfx = {"main": "CORAL", "zs_check": "CORAL_zs_check", "shuffled_target": "CORAL_shuffled_target"}[mode]
    json.dump(meta, open(f"{out_dir}/config_k2_{tag}_{sfx}.json", "w"), indent=1, ensure_ascii=False)

    XA, yA, _ = LOADERS["A"](paths["A"])
    rows = []
    for s in a.sources:
        pair = PAIR_OF[s]; P = PAIRS[pair]
        Xs, ys = LOADERS[s](paths[s])[:2]
        Cs_, Ct_ = concepts(pair, s, Xs, P["main"]), concepts(pair, "A", XA, P["main"])
        assert sorted(Cs_.columns) == sorted(KN["sources"][s]["L0"]["shared_concepts"]), (s, list(Cs_.columns))
        Zs = Enc("rank", P["binary"]).fit_source(Cs_)               # as in k2_run.py (ZS)
        for r, sp in enumerate(SP):
            tr_all, te = np.array(sp["train"]), np.array(sp["test"])
            enc_t = Enc("rank", P["binary"]); enc_t.fit_source(Ct_.iloc[tr_all])
            Zt = enc_t.src.transform(Ct_)
            if a.check:
                A, gap = np.eye(Zs.shape[1]), np.nan
            else:
                A, gap = coral_matrix(Zs, Zt[tr_all])
            lr = LogisticRegression(**G0["LR"]).fit(Zs @ A, ys)
            z = lr.decision_function(Zt[te])
            y = yA[te].copy()
            if a.shuffle_target:
                y = np.random.RandomState(12345 + r).permutation(y)
            br, ece = brier_ece(y, SIGMOID(z))
            rows.append(dict(target="A", source=s, level="L0", group=None, method="CORAL_ID" if a.check else "CORAL", k="zero",
                             rep=r, draw=0, pr_auc=average_precision_score(y, z), auc_roc=roc_auc_score(y, z), cfg=tag,
                             brier=br, ece=ece, cov_gap=gap, n_test=len(te), pos_rate_test=float(y.mean())))
    R_ = pd.DataFrame(rows)

    if a.check:
        fs = [f for f in glob.glob("results/k2/results_k2_*_cpu*.csv")]
        k2 = pd.concat([pd.read_csv(f, dtype={"k": str}) for f in fs])
        zs = k2[(k2.method == "ZS") & (k2.level == "L0")][["source", "rep", "pr_auc", "auc_roc"]].drop_duplicates(["source", "rep"])
        m = R_.merge(zs, on=["source", "rep"], suffixes=("", "_zs"))
        m["dev_pr_auc"] = (m.pr_auc - m.pr_auc_zs).abs(); m["dev_auc_roc"] = (m.auc_roc - m.auc_roc_zs).abs()
        m[["source", "rep", "pr_auc", "pr_auc_zs", "dev_pr_auc", "auc_roc", "auc_roc_zs", "dev_auc_roc"]].to_csv(
            f"{out_dir}/zs_check.csv", index=False)
        dmax = max(m.dev_pr_auc.max(), m.dev_auc_roc.max())
        ok = len(m) == len(R_) == len(a.sources) * a.R and dmax < 1e-12
        msg = f"Check (alignment = I): {len(m)}/{len(R_)} values match ZS of results/k2, largest deviation {dmax:.1e} -> {'PASS' if ok else 'FAIL'}"
        open(f"{out_dir}/zs_check.txt", "w").write(msg + "\n"); print(msg)
        return
    out = f"{out_dir}/results_k2_{tag}_{sfx}.csv"
    R_.to_csv(out, index=False)
    print(R_.groupby("source").agg(pr_auc=("pr_auc", "mean"), auc_roc=("auc_roc", "mean"), pos=("pos_rate_test", "mean"),
                                   cov_gap=("cov_gap", "mean"), n=("rep", "size")).round(4).to_string())
    print("Saved", out)


if __name__ == "__main__":
    main()

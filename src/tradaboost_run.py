"""
tradaboost_run.py: TrAdaBoost (Dai et al., ICML 2007) as an additional transfer baseline for Gate 0 and K2-L0.
Separate comparison family, registered in prereg/prereg_tradaboost.yaml; it does not change the registered Holm
families of Gate 0 and K2.

    python src/tradaboost_run.py --setting g0 --pair AB --data A=... B=...     # Gate 0, both directions A->B and B->A
    python src/tradaboost_run.py --setting g0 --pair AC --data A=... C=...     # Gate 0, both directions A->C and C->A
    python src/tradaboost_run.py --setting k2l0 --data A=... B=... C=...       # K2: target A, level L0, sources B and C, M = 5
    python src/tradaboost_run.py ... --check-zs          # zero-shot only, compared with Gate 0 / K2 (pipeline check)
    python src/tradaboost_run.py ... --shuffle-target --R 5                    # floor check, run before the main run

Feature space: shared concepts of the main set of the pair (AB: canon4; AC: core), C1 alignment in both domains,
i.e. exactly the zero-shot space of Gate 0 and K2. The target aligner is fitted on the features (no labels) of the
training part of each split, as in Gate 0. Two configurations: TRADA (uniform initialisation, main), TRADA_BAL
(balanced, sensitivity). The main run is made only AFTER prereg/prereg_tradaboost.yaml has been committed.
"""
import argparse, glob, hashlib, json, os, time
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from gate0_pair import CFG as G0
from k2_run import f1_gmean_at_prior
from zero_shot_pair import Enc
from pairs import LOADERS, PAIRS, concepts, parse_data_args
from tradaboost import tradaboost_fit, tradaboost_score

PREREG = "prereg/prereg_tradaboost.yaml"
G0_DIR = {"AB": "results/gate0/AB", "AC": "results/gate0/AC"}
K2_SPLITS = "prereg/splits_A_R30_M5.json"
PAIR_OF = {"B": "AB", "C": "AC"}
INITS = {"TRADA": "uniform", "TRADA_BAL": "balanced"}


def git_state():
    """Checked-out commit and a flag for uncommitted changes in tracked files (written to the configuration file)."""
    import subprocess
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
        return dict(git_head=head or None, git_dirty=bool(st.stdout.strip()))
    except Exception:
        return dict(git_head=None, git_dirty=None)


def jobs(a, D):
    """List of (target, source, pair, split file, k values, number of draws)."""
    if a.setting == "g0":
        d1, d2 = PAIRS[a.pair]["domains"]
        return [(t, s, a.pair, f"{G0_DIR[a.pair]}/splits_{t}_R30.json", a.ks or ["10", "20", "50", "100", "200", "500"], 1)
                for t, s in ((d1, d2), (d2, d1))]
    sha = yaml.safe_load(open("prereg/prereg_k2.yaml"))["splits_sha256"]
    assert hashlib.sha256(open(K2_SPLITS).read().encode()).hexdigest() == sha, "K2 split file differs from the pre-registration"
    return [("A", s, PAIR_OF[s], K2_SPLITS, a.ks or ["10", "20", "50", "100"], a.M) for s in ("B", "C")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=["g0", "k2l0"], required=True)
    ap.add_argument("--pair", choices=["AB", "AC"])
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--R", type=int, default=30); ap.add_argument("--M", type=int, default=5)
    ap.add_argument("--ks", nargs="*", default=None)
    ap.add_argument("--check-zs", action="store_true")
    ap.add_argument("--shuffle-target", action="store_true")
    ap.add_argument("--out", default="results/tradaboost")
    ap.add_argument("--allow-dirty", action="store_true", help="allow running with uncommitted changes (trials only)")
    a = ap.parse_args()
    assert a.setting == "k2l0" or a.pair, "--setting g0 needs --pair"
    main_run = not (a.check_zs or a.shuffle_target)
    gs = git_state()
    if main_run:
        assert os.path.exists(PREREG), "prereg/prereg_tradaboost.yaml is missing (must be committed before the main run)"
        if not str(yaml.safe_load(open(PREREG)).get("frozen_commit") or "").strip():
            raise SystemExit("prereg_tradaboost.yaml has no frozen_commit: only --check-zs or --shuffle-target may be run")
        if gs["git_dirty"] and not a.allow_dirty:
            raise SystemExit("Tracked files have uncommitted changes: commit (and push) before the main run")
    paths = parse_data_args(a.data)
    D = {d: LOADERS[d](p)[:2] for d, p in paths.items()}
    name = a.pair if a.setting == "g0" else "k2l0"
    cfg = dict(setting=a.setting, pair=name, R=a.R, M=a.M, ks=a.ks, inits=INITS, shuffle_target=a.shuffle_target,
               check_zs=a.check_zs, n_rounds=50, max_depth=3,
               prereg_file_sha256=hashlib.sha256(open(PREREG, "rb").read()).hexdigest() if os.path.exists(PREREG) else None)
    tag = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
    suffix = "zs_check" if a.check_zs else ("shuffled_target" if a.shuffle_target else "cpu")
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(cfg, cfg=tag, code_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                   tradaboost_sha256=hashlib.sha256(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tradaboost.py"), "rb").read()).hexdigest(), **gs,
                   started=time.strftime("%Y-%m-%d %H:%M:%S %z")),
              open(f"{a.out}/config_tradaboost_{name}_{tag}_{suffix}.json", "w"), indent=1, ensure_ascii=False)
    rows, t0 = [], time.time()

    for tgt, src, pair, sp_file, KS, M in jobs(a, D):
        P = PAIRS[pair]; (Xs, ys), (Xt, yt) = D[src], D[tgt]
        Cs, Ct = concepts(pair, src, Xs, P["main"]), concepts(pair, tgt, Xt, P["main"])
        Zs = Enc("rank", P["binary"]).fit_source(Cs)                 # source: all rows, as the Gate 0 source model
        lr_src = LogisticRegression(**G0["LR"]).fit(Zs, ys) if a.check_zs else None
        SP = json.load(open(sp_file))[:a.R]
        y_eval = yt.copy()
        level = "G0" if a.setting == "g0" else "L0"
        for r, s in enumerate(SP):
            tr_all, te = np.array(s["train"]), np.array(s["test"])
            if a.shuffle_target:
                y_eval[te] = np.random.RandomState(12345 + r).permutation(yt[te])
            enc_t = Enc("rank", P["binary"]); enc_t.fit_source(Ct.iloc[tr_all])   # target-side C1: no labels
            Zt = enc_t.src.transform(Ct)
            base = dict(setting=a.setting, pair=pair, target=tgt, source=src, level=level, rep=r, cfg=tag,
                        n_test=len(te), pos_rate_test=float(y_eval[te].mean()))
            if a.check_zs:
                z = lr_src.decision_function(Zt)[te]
                rows.append(dict(base, method="ZS", k="zero", draw=0, pr_auc=average_precision_score(y_eval[te], z),
                                 auc_roc=roc_auc_score(y_eval[te], z)))
                continue
            draws = [s["k"]] if a.setting == "g0" else s["draws"][:M]
            for m, draw in enumerate(draws):
                for k in KS:
                    tr = np.array(draw[k]); ytr = yt[tr]
                    if a.shuffle_target:
                        ytr = np.random.RandomState(12345 + 1000 * r + 10 * m + int(k)).permutation(ytr)
                    for meth, init in INITS.items():
                        mdl = tradaboost_fit(Zs, ys, Zt[tr], ytr, init=init, seed=r)
                        sc = tradaboost_score(mdl, Zt[te])
                        f1, gm = f1_gmean_at_prior(y_eval[te], sc, float(ytr.mean()))
                        rows.append(dict(base, method=meth, k=k, draw=m, pr_auc=average_precision_score(y_eval[te], sc),
                                         auc_roc=roc_auc_score(y_eval[te], sc), f1=f1, gmean=gm))
            print(f"  [TRADA {name}] target {tgt} <- source {src}: split {r} done ({time.time() - t0:.0f}s)", flush=True)
    out = pd.DataFrame(rows)
    f = f"{a.out}/results_tradaboost_{name}_{tag}_{suffix}.csv"
    out.to_csv(f, index=False)
    print("Saved", len(out), "rows to", f)
    if a.check_zs:
        check_zs(out, a.setting, a.pair)


def check_zs(out, setting, pair):
    """Compare the zero-shot just computed with the published results (Gate 0, or the first K2 run)."""
    if setting == "g0":
        fs = [f for f in glob.glob(f"{G0_DIR[pair]}/results_gate0_*cpu.csv") if "_tie_" not in f]
        ref = pd.concat([pd.read_csv(f, dtype={"k": str}) for f in fs])
        ref = ref[ref.method == "ZS"][["target", "rep", "pr_auc"]]
        key = ["target", "rep"]
    else:
        fs = glob.glob("results/k2_first_run/results_k2_*_cpu_rep*.csv")
        ref = pd.concat([pd.read_csv(f, dtype={"k": str}) for f in fs])
        ref = ref[(ref.method == "ZS") & (ref.level == "L0")][["source", "rep", "pr_auc"]]
        key = ["source", "rep"]
    m = out.merge(ref, on=key, suffixes=("", "_ref"))
    dev = (m.pr_auc - m.pr_auc_ref).abs().max()
    print(f"ZS check: {len(m)} value pairs, largest absolute deviation = {dev:.2e} ->", "PASS" if dev < 1e-9 else "FAIL")


if __name__ == "__main__":
    main()

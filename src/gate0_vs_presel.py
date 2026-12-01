"""Gate 0: transfer method - PRESEL, paired by split (deviation list, entry 46).
Post-hoc robustness check, not part of the pre-registration; no models are run, only committed results are read.
    python src/gate0_vs_presel.py        # run from the repository root
- Transfer: the 8 Gate 0 methods (TR in gate0_decision.py), read as in gate0_decision.main (TBHTL* dropped).
- PRESEL: results/gate0_supplement/results_new_<target>.csv (same split file splits_<target>_R30.json as Gate 0).
- ZS uses no target labels: the k = "zero" rows are paired with PRESEL at each k = 10, 20, 50.
- Nadeau-Bengio corrected CI (0.25) with exactly the corrected() function of gate0_decision.py; Gate 0 rule: GO if
  delta >= 0.02 and the lower bound > 0.
- "Significantly worse": upper bound < 0. Holm over the 24 tests of one direction, for reporting only.
Writes results/gate0_supplement/gate0_presel_tests.csv, gate0_presel_summary.csv, config_gate0_presel.json (commit, Git state).
"""
import glob, json, os, platform, subprocess, sys
from datetime import datetime, timezone, timedelta
import pandas as pd

sys.path.insert(0, os.getcwd())
from gate0_decision import corrected, holm, TR, KS_DECIDE, RATIO  # noqa: E402

G0 = {"AB": "results/gate0/AB", "AC": "results/gate0/AC", "AD": "results/gate0/AD"}
SOURCE = {("AB", "A"): "B", ("AB", "B"): "A", ("AC", "A"): "C", ("AC", "C"): "A", ("AD", "A"): "D", ("AD", "D"): "A"}
OUT = "results/gate0_supplement"


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
        return dict(git_head=head or None, git_dirty=bool(st.stdout.strip()), git_status=st.stdout.strip())
    except OSError:
        return dict(git_head=None, git_dirty=None, git_status=None)


def read_gate0(folder):
    files = sorted(glob.glob(f"{folder}/results_gate0_[A-D][A-D]_*.csv"))
    r = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    r = r[~r.method.astype(str).str.startswith("TBHTL")]
    r["k"] = r["k"].astype(str)
    return r, files


def main():
    config = dict(purpose="Gate 0: transfer - PRESEL (deviation list, entry 46)", ratio=RATIO,
                  ks=KS_DECIDE, methods=TR, **git_state(),
                  python=sys.version.split()[0], pandas=pd.__version__, platform=platform.platform(),
                  started=datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S %z"))
    inputs, rows = [], []
    for pair, folder in G0.items():
        r, files = read_gate0(folder); inputs += files
        for tgt in pair:
            f = f"{OUT}/results_new_{tgt}.csv"
            if f not in inputs:
                inputs.append(f)
            p = pd.read_csv(f, dtype={"k": str})
            rt = r[r.target == tgt]
            zs = rt[rt.method == "ZS"].set_index("rep").pr_auc
            for k in KS_DECIDE:
                base = p[(p.method == "PRESEL") & (p.k == k)].set_index("rep").pr_auc
                rk = rt[rt.k == k]
                for m in TR:
                    cand = zs if m == "ZS" else rk[rk.method == m].set_index("rep").pr_auc
                    if not len(cand):
                        continue
                    # check the pairing by split: one row per rep, all R = 30 pairs
                    assert cand.index.is_unique and base.index.is_unique, (tgt, k, m)
                    d = (cand - base).dropna()
                    assert len(d) == 30, (tgt, k, m, len(d))
                    mean, lo, hi, pv = corrected(d.to_numpy())
                    rows.append(dict(pair=pair, source=SOURCE[(pair, tgt)], target=tgt, k=k, method=m,
                                     presel_pr=base.mean(), method_pr=cand.mean(), delta=mean, ci_lo=lo, ci_hi=hi,
                                     p_corr=pv, n_rep=len(d)))
    T = pd.DataFrame(rows)
    for _, g in T.groupby(["pair", "target"]):
        T.loc[g.index, "p_holm"] = holm(g.p_corr.to_numpy())
    T["meets_GO"] = (T.delta >= 0.02) & (T.ci_lo > 0)
    T["significantly_better"] = T.ci_lo > 0
    T["significantly_worse"] = T.ci_hi < 0
    T["exploratory"] = (T.source == "D") | (T.target == "D")
    os.makedirs(OUT, exist_ok=True)
    T.to_csv(f"{OUT}/gate0_presel_tests.csv", index=False)

    summary = []
    for (pair, tgt), g in T.groupby(["pair", "target"], sort=False):
        b = g.loc[g.delta.idxmax()]
        summary.append(dict(direction=f"{b.source}->{tgt}", exploratory=bool(b.exploratory), n_tests=len(g), meets_GO=int(g.meets_GO.sum()),
                            significantly_better=int(g.significantly_better.sum()), significantly_worse=int(g.significantly_worse.sum()),
                            delta_max=b.delta, ci_lo=b.ci_lo, ci_hi=b.ci_hi, method=b.method, k=b.k))
    S = pd.DataFrame(summary)
    S.to_csv(f"{OUT}/gate0_presel_summary.csv", index=False)
    config["inputs"] = inputs
    with open(f"{OUT}/config_gate0_presel.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(config, fh, ensure_ascii=False, indent=1)
        fh.write("\n")

    pd.set_option("display.width", 200)
    print(S.round(3).to_string(index=False))
    main_dirs = T[~T.exploratory]
    print(f"\nTotal: {int(T.meets_GO.sum())}/{len(T)} tests meet the Gate 0 rule; {int(T.significantly_better.sum())} significantly better; "
          f"four main directions: {int(main_dirs.significantly_worse.sum())}/{len(main_dirs)} significantly worse.")
    print(f"Git state: HEAD {config['git_head']}, dirty = {config['git_dirty']}")


if __name__ == "__main__":
    main()

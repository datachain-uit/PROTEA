"""K2: Holm for the family "transfer - PRESEL" restricted to k <= 50 (deviation list, entries 49 and 51).
Post-hoc analysis: the Holm family of the comparison with PRESEL is changed from 36 tests (40 at L0, including k = 100)
to the k <= 50 tests, as in the family of the K2 rule. The paper reports the pre-registered family (entry 51).
No models are run: only the committed results/k2/k2_tests.csv is read.
    python src/k2_presel_holm_k50.py        # run from the repository root
- Rows: family = "Report: transfer - preselected target-only" (vs = PRESEL), k in {10, 20, 50}: 276 tests.
- Holm with exactly the holm() function of k2_eval.py, within each (source, level): 27 tests, 30 at L0 (as the GO family).
  k2_eval.py computes the Holm of this family over 36 tests (40 at L0), including k = 100; that column is unchanged.
- meets_GO_k50: delta >= 0.02 and p_holm_k50 < 0.05.
Writes results/k2/k2_presel_holm_k50.csv and config_k2_presel_holm_k50.json (HEAD, Git state).
Does not modify k2_tests.csv or k2_eval.py.
"""
import json, os, platform, subprocess, sys
from datetime import datetime, timezone, timedelta
import pandas as pd

sys.path.insert(0, os.getcwd())
from k2_eval import holm  # noqa: E402

SOURCE = "results/k2/k2_tests.csv"
FAMILY = "Report: transfer - preselected target-only"
OUT = "results/k2"


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
        return dict(git_head=head or None, git_dirty=bool(st.stdout.strip()), git_status=st.stdout.strip())
    except OSError:
        return dict(git_head=None, git_dirty=None, git_status=None)


def main():
    t = pd.read_csv(SOURCE, dtype={"k": str})
    p = t[(t.family == FAMILY) & t.k.isin(["10", "20", "50"])].copy()
    assert (p.vs == "PRESEL").all()
    assert len(p) == 276, len(p)
    p["p_holm_k50"] = float("nan")
    for _, idx in p.groupby(["source", "level"]).groups.items():
        p.loc[idx, "p_holm_k50"] = holm(p.loc[idx, "p_corrected"].to_numpy())
    n_tests = p.groupby(["source", "level"]).size()
    assert set(n_tests.unique()) <= {27, 30}, n_tests.to_dict()
    p["meets_GO_k50"] = (p.delta >= 0.02) & (p.p_holm_k50 < 0.05)
    cols = ["source", "level", "k", "method", "delta", "ci_lo", "ci_hi", "p_corrected", "p_holm_k50", "meets_GO_k50"]
    T = p[cols].sort_values(["source", "level", "method", "k"], key=lambda s: s.astype(int) if s.name == "k" else s)
    T.to_csv(f"{OUT}/k2_presel_holm_k50.csv", index=False, float_format="%.6f", lineterminator="\n")

    config = dict(purpose="Holm over k <= 50 for the K2 family transfer - PRESEL (deviation list, entry 49)",
                  source=SOURCE, family=FAMILY, n_tests=int(len(T)), n_tests_per_family={f"{s}|{l}": int(n) for (s, l), n in n_tests.items()}, **git_state(),
                  python=sys.version.split()[0], pandas=pd.__version__, platform=platform.platform(),
                  started=datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S %z"))
    with open(f"{OUT}/config_k2_presel_holm_k50.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(config, fh, ensure_ascii=False, indent=1); fh.write("\n")

    sig = T[T.p_holm_k50 < 0.05]
    print(f"{len(T)} tests; meeting (delta >= 0.02, Holm p < 0.05): {int(T.meets_GO_k50.sum())}; significant: {len(sig)} "
          f"(negative {int((sig.delta < 0).sum())}, positive {int((sig.delta > 0).sum())})")
    print("Significantly negative by method:", sig[sig.delta < 0].method.value_counts().to_dict())
    pd.set_option("display.width", 200)
    print(T[(T.method == "CORAL") & (T.source == "B")].round(4).to_string(index=False))
    print(f"Git state: HEAD {config['git_head']}, dirty = {config['git_dirty']}")


if __name__ == "__main__":
    main()

"""Learning-curve values of Gate 0: best PR-AUC by k (deviation list, entries 47 and 50).
Descriptive, not a new test: reads only the committed gate0_learning_curve_table.csv (mean of 30 splits).
    python src/learning_curves.py      # run from the repository root
- Baseline: highest PR-AUC among the target-only models (TO in gate0_decision.py) at each k (chosen after the fact).
- Transfer: highest PR-AUC among the 7 transfer methods that use target labels (TR without ZS) at each k (chosen after the fact).
- Three targets of the four main directions: IBM (sources Job Change, HR 14,999), Job Change (source IBM),
  HR 14,999 (source IBM).
- k <= 50 is the range of the registered tests; values above k = 50 are descriptive only.
Writes results/gate0_summary/learning_curves.csv (the values behind the learning-curve figure of the paper),
learning_curves_positive_rate.csv (test positive rate per target = PR-AUC of a random ranking) and
config_learning_curves.json (HEAD, Git state).
"""
import glob, json, os, platform, subprocess, sys
from datetime import datetime, timezone, timedelta
import pandas as pd

sys.path.insert(0, os.getcwd())
from gate0_decision import TO, TR, K_ORDER  # noqa: E402

OUT = "results/gate0_summary"
# (target, [(results folder, source)])
PANELS = [("A", [("results/gate0/AB", "B"), ("results/gate0/AC", "C")]),
          ("B", [("results/gate0/AB", "A")]),
          ("C", [("results/gate0/AC", "A")])]
KS = ["10", "20", "50", "100", "200", "500", "full"]
assert KS == K_ORDER


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
        return dict(git_head=head or None, git_dirty=bool(st.stdout.strip()), git_status=st.stdout.strip())
    except OSError:
        return dict(git_head=None, git_dirty=None, git_status=None)


def positive_rate(folder, tgt):
    """Mean positive rate of the target test sets (PR-AUC of a random ranking)."""
    f = sorted(glob.glob(f"{folder}/results_gate0_*_cpu.csv"))[0]
    r = pd.read_csv(f)
    return r[r.target == tgt].pos_rate_test.mean(), f


def main():
    inputs, rows, rates = [], [], {}
    for tgt, sources in PANELS:
        base = None
        for folder, src in sources:
            f = f"{folder}/gate0_learning_curve_table.csv"; inputs.append(f)
            c = pd.read_csv(f, dtype={"k": str}); c = c[c.target == tgt]
            b = c[c.method.isin(TO)].groupby("k").pr_auc.max().reindex(KS)
            t = c[c.method.isin([m for m in TR if m != "ZS"])].groupby("k").pr_auc.max().reindex(KS)
            assert b.notna().all() and t.notna().all(), (folder, tgt)
            if base is None:
                base = b
            else:  # the target-only baseline must be the same across pairs (same target split file)
                assert (base - b).abs().max() < 1e-9, (folder, tgt)
            for k in KS:
                rows.append(dict(target=tgt, source=src, k=k, best_target_only=b[k], best_transfer=t[k]))
        pr, fr = positive_rate(sources[0][0], tgt); inputs.append(fr)
        rates[tgt] = (pr, fr)
    os.makedirs(OUT, exist_ok=True)
    V = pd.DataFrame(rows)
    V.to_csv(f"{OUT}/learning_curves.csv", index=False, float_format="%.6f", lineterminator="\n")
    P = pd.DataFrame([dict(target=d, test_positive_rate=v[0], source_file=v[1]) for d, v in rates.items()])
    P.to_csv(f"{OUT}/learning_curves_positive_rate.csv", index=False, float_format="%.6f", lineterminator="\n")
    config = dict(purpose="Values of the Gate 0 learning-curve figure, PR-AUC by k (deviation list, entries 47 and 50)",
                  **git_state(), inputs=sorted(set(inputs)), python=sys.version.split()[0], pandas=pd.__version__,
                  platform=platform.platform(),
                  started=datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S %z"))
    with open(f"{OUT}/config_learning_curves.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(config, fh, ensure_ascii=False, indent=1); fh.write("\n")

    pd.set_option("display.width", 200)
    print("Strongest target-only baseline:")
    print(V.drop_duplicates(["target", "k"]).pivot(index="target", columns="k", values="best_target_only")[KS].round(3).to_string())
    print("\nBest transfer at each k:")
    print(V.pivot_table(index=["target", "source"], columns="k", values="best_transfer")[KS].round(3).to_string())
    print("\nTest positive rate:"); print(P[["target", "test_positive_rate"]].round(3).to_string(index=False))
    print(f"\nGit state: HEAD {config['git_head']}, dirty = {config['git_dirty']}")


if __name__ == "__main__":
    main()

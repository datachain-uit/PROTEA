"""K2: apply the GO criterion as first registered to the first run and to the main run (deviation list, entry 52).
Re-check of numbers in the paper, not part of the pre-registration; no models are run: only the committed k2_tests.csv
of both runs is read.
    python src/k2_registered_rule.py        # run from the repository root
- First run: results/k2_first_run/k2_tests.csv (under the rule as first registered; no TabPFN v2 and no CORAL yet).
  Main run: results/k2/k2_tests.csv (after the amendments; with TabPFN v2 and CORAL at L0).
- GO family: family = "GO: transfer - strongest target-only" (against the strongest target-only baseline of each
  (source, level, k)).
- Registered criterion (prereg/prereg_k2.yaml as first registered): at some k <= 50, delta >= 0.02 and the 95% CI with the
  Nadeau-Bengio correction excludes 0 (ci_lo > 0); and no negative transfer beyond 0.01 at k = 100. The k = 100
  condition is computed for the same method (wording of the amended version); column k100_ok lets readers apply
  another reading.
- Amended criterion: delta >= 0.02 and Holm-adjusted p < 0.05, family = all transfer methods x k <= 50 of one
  (source, level). Holm recomputed with the holm() function of k2_eval.py on the k <= 50 rows of the GO family for both runs.
Writes results/k2/k2_registered_rule.csv (per test), k2_registered_rule_summary.csv (per source x level) and
config_k2_registered_rule.json (HEAD, Git state). Earlier result files are not modified.
"""
import json, os, platform, subprocess, sys
from datetime import datetime, timezone, timedelta
import pandas as pd

sys.path.insert(0, os.getcwd())
from k2_eval import holm  # noqa: E402

RUNS = {"first": "results/k2_first_run/k2_tests.csv", "main": "results/k2/k2_tests.csv"}
FAMILY = "GO: transfer - strongest target-only"
OUT = "results/k2"


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
        return dict(git_head=head or None, git_dirty=bool(st.stdout.strip()), git_status=st.stdout.strip())
    except OSError:
        return dict(git_head=None, git_dirty=None, git_status=None)


def one_run(name, f):
    t = pd.read_csv(f, dtype={"k": str})
    g = t[t.family == FAMILY].copy()
    k100 = g[g.k == "100"].set_index(["source", "level", "method"]).delta.rename("delta_k100")
    p = g[g.k.isin(["10", "20", "50"])].copy()
    p["p_holm_k50"] = float("nan")
    for _, idx in p.groupby(["source", "level"]).groups.items():
        p.loc[idx, "p_holm_k50"] = holm(p.loc[idx, "p_corrected"].to_numpy())
    p = p.join(k100, on=["source", "level", "method"])
    p["k100_ok"] = p.delta_k100 >= -0.01
    p["meets_registered"] = (p.delta >= 0.02) & (p.ci_lo > 0) & p.k100_ok
    p["meets_amended"] = (p.delta >= 0.02) & (p.p_holm_k50 < 0.05) & p.k100_ok
    p.insert(0, "run", name)
    return p.rename(columns={"vs": "baseline", "pr_vs": "pr_baseline"})


def main():
    T = pd.concat([one_run(name, f) for name, f in RUNS.items()], ignore_index=True)
    cols = ["run", "source", "level", "k", "method", "baseline", "pr_method", "pr_baseline", "delta", "ci_lo", "ci_hi",
            "p_corrected", "p_holm_k50", "delta_k100", "k100_ok", "meets_registered", "meets_amended"]
    T = T[cols].sort_values(["run", "source", "level", "method", "k"],
                            key=lambda s: s.astype(int) if s.name == "k" else s)
    T.to_csv(f"{OUT}/k2_registered_rule.csv", index=False, float_format="%.6f", lineterminator="\n")

    summary = []
    for (run, s, l), g in T.groupby(["run", "source", "level"], sort=False):
        d = g[g.meets_registered]
        summary.append(dict(run=run, source=s, level=l, n_tests=len(g),
                            GO_registered=bool(len(d)), GO_amended=bool(g.meets_amended.any()),
                            tests_meeting_registered="; ".join(f"{m}@k={k}" for m, k in zip(d.method, d.k))))
    S = pd.DataFrame(summary)
    S.to_csv(f"{OUT}/k2_registered_rule_summary.csv", index=False, lineterminator="\n")

    config = dict(purpose="GO criterion as first registered, on the first and main K2 runs (deviation list, entry 52)",
                  source=RUNS, family=FAMILY, **git_state(), python=sys.version.split()[0], pandas=pd.__version__,
                  platform=platform.platform(),
                  started=datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S %z"))
    with open(f"{OUT}/config_k2_registered_rule.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(config, fh, ensure_ascii=False, indent=1); fh.write("\n")

    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 120)
    print(S.to_string(index=False))
    d = T[T.meets_registered]
    print("\nTests meeting the registered criterion:")
    print(d[["run", "source", "level", "k", "method", "baseline", "delta", "ci_lo", "ci_hi", "p_holm_k50", "delta_k100"]]
          .round(4).to_string(index=False))
    print(f"\nGit state: HEAD {config['git_head']}, dirty = {config['git_dirty']}")


if __name__ == "__main__":
    main()

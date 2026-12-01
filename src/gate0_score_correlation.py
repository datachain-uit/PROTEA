"""
gate0_score_correlation.py: standard deviation of the paired difference (transfer - target-only) over the 30 splits in
the A<->C directions of Gate 0.

Explains the large MDE in direction A->C by the variance of the paired difference, not by the positive rate. The compared
pair is exactly the one used for the MDE in results/gate0_summary/gate0_mde.csv; per-split scores come from
results/gate0/AC/. Descriptive analysis of committed results; no models are run and no new labels are used.

    python src/gate0_score_correlation.py
    -> results/gate0_summary/gate0_score_correlation.csv, results/gate0_summary/config_gate0_score_correlation.json
"""
import json
import pandas as pd
from env_info import environment_info, git_state

json.dump(dict(**git_state(), **environment_info()),
          open("results/gate0_summary/config_gate0_score_correlation.json", "w"), indent=1)
d = 'results/gate0/AC/'
x = pd.concat(pd.read_csv(d + f) for f in ['results_gate0_AC_49df37eb_cpu.csv',
              'results_gate0_AC_49df37eb_rankrf.csv', 'results_gate0_AC_49df37eb_TabPFN.csv'])
m = pd.read_csv('results/gate0_summary/gate0_mde.csv')
rows = []
for _, r in m[m.direction.isin(['A->C', 'C->A'])].iterrows():
    s = x[(x.target == r.direction[-1]) & (x.k.astype(str) == str(r.k))]
    p = s.pivot_table(index='rep', columns='method', values='pr_auc')
    b, t = p[r.target_baseline], p[r.best_transfer]
    rows.append(dict(direction=r.direction, k=r.k, sd_delta=(t - b).std(),
                     sd_target=b.std(), sd_transfer=t.std(), correlation=b.corr(t)))
pd.DataFrame(rows).to_csv('results/gate0_summary/gate0_score_correlation.csv', index=False)

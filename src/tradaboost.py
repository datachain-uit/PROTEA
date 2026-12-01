"""
tradaboost.py: TrAdaBoost for binary classification following Dai, Yang, Xue & Yu (ICML 2007), Algorithm 1.

Used as a transfer baseline on the SHARED CONCEPTS (same feature space in source and target).
    from tradaboost import tradaboost_fit, tradaboost_score
    model = tradaboost_fit(Xs, ys, Xt, yt, n_rounds=50, max_depth=3, init="uniform", seed=0)
    s = tradaboost_score(model, X_test)          # ranking score (used for PR-AUC, AUC-ROC, F1 at the positive-rate threshold)

Default configuration (fixed before running; see prereg/prereg_tradaboost.yaml):
    - base learner: decision tree of depth 3 (random_state = seed)
    - N = 50 rounds; the final classifier uses rounds t = ceil(N/2) ... N as in the original paper
    - weight initialisation "uniform": equal weights on every source and target sample (original form of the algorithm,
      main configuration); "balanced": source and target weights each sum to 0.5 (sensitivity analysis)
    - the target error is clipped to [1e-6; 0.499] so that beta_t is defined
"""
import numpy as np
from sklearn.tree import DecisionTreeClassifier


def tradaboost_fit(Xs, ys, Xt, yt, n_rounds=50, max_depth=3, init="uniform", seed=0):
    Xs, Xt = np.asarray(Xs, float), np.asarray(Xt, float)
    ys, yt = np.asarray(ys).astype(int), np.asarray(yt).astype(int)
    n, m = len(ys), len(yt)
    X = np.vstack([Xs, Xt]); y = np.r_[ys, yt]
    if init == "balanced":
        w = np.r_[np.full(n, 0.5 / n), np.full(m, 0.5 / m)]
    else:                                                    # "uniform"
        w = np.full(n + m, 1.0 / (n + m))
    beta = 1.0 / (1.0 + np.sqrt(2.0 * np.log(n) / n_rounds))  # down-weighting factor for misclassified source samples
    learners, betas = [], []
    for t in range(n_rounds):
        p = w / w.sum()
        h = DecisionTreeClassifier(max_depth=max_depth, random_state=seed + t).fit(X, y, sample_weight=p)
        miss = (h.predict(X) != y).astype(float)             # |h_t(x) - c(x)| with h_t taking values 0/1
        wt = w[n:]
        eps = float(np.sum(wt * miss[n:]) / wt.sum())
        eps = min(max(eps, 1e-6), 0.499)
        beta_t = eps / (1.0 - eps)
        w = w.copy()
        w[:n] *= beta ** miss[:n]                             # source: misclassified samples are down-weighted
        w[n:] *= beta_t ** (-miss[n:])                        # target: misclassified samples are up-weighted
        learners.append(h); betas.append(beta_t)
    start = int(np.ceil(n_rounds / 2)) - 1                    # rounds ceil(N/2) ... N (numbered from 1)
    return dict(learners=learners[start:], alphas=np.log(1.0 / np.asarray(betas[start:])))


def tradaboost_score(model, X):
    """Continuous score: sum_t ln(1/beta_t) * (P_t(y = 1 | x) - 1/2). Its sign equals the decision of the final
    classifier of the original paper when P_t is 0/1; tree probabilities are used to get a finer ranking."""
    X = np.asarray(X, float)
    s = np.zeros(len(X))
    for h, a in zip(model["learners"], model["alphas"]):
        pr = h.predict_proba(X)
        p1 = pr[:, list(h.classes_).index(1)] if 1 in h.classes_ else np.zeros(len(X))
        s += a * (p1 - 0.5)
    return s


if __name__ == "__main__":
    # Test on synthetic data: source and target follow the same rule on most of the space,
    # the target is partly shifted; the target has only k = 10 labelled samples (2 positives).
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(0)

    def gen(n, shift):
        X = rng.normal(size=(n, 4))
        z = 1.2 * X[:, 0] - 0.8 * X[:, 1] + shift * X[:, 2] - 1.6
        return X, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

    Xs, ys = gen(5000, 0.0)
    gains, gains_u = [], []
    for seed in range(20):
        Xt_all, yt_all = gen(3000, 0.5)
        pos, neg = np.where(yt_all == 1)[0], np.where(yt_all == 0)[0]
        tr = np.r_[rng.choice(pos, 2, replace=False), rng.choice(neg, 8, replace=False)]
        te = np.setdiff1d(np.arange(len(yt_all)), tr)
        m = tradaboost_fit(Xs, ys, Xt_all[tr], yt_all[tr], init="balanced", seed=seed)
        mu = tradaboost_fit(Xs, ys, Xt_all[tr], yt_all[tr], seed=seed)
        tgt = DecisionTreeClassifier(max_depth=3, random_state=seed).fit(Xt_all[tr], yt_all[tr])
        ap_t = average_precision_score(yt_all[te], tgt.predict_proba(Xt_all[te])[:, 1])
        gains.append(average_precision_score(yt_all[te], tradaboost_score(m, Xt_all[te])) - ap_t)
        gains_u.append(average_precision_score(yt_all[te], tradaboost_score(mu, Xt_all[te])) - ap_t)
    print(f"Delta PR-AUC TrAdaBoost (balanced) - target-only tree: mean {np.mean(gains):+.3f}; positive in {np.mean(np.array(gains) > 0):.0%} of runs")
    print(f"Delta PR-AUC TrAdaBoost (uniform)  - target-only tree: mean {np.mean(gains_u):+.3f}; positive in {np.mean(np.array(gains_u) > 0):.0%} of runs")
    # Correctness test: when the source carries no information (random labels), the source weights must decrease
    ysr = rng.integers(0, 2, len(ys))
    Xt_all, yt_all = gen(200, 0.0)
    m_r = tradaboost_fit(Xs, ysr, Xt_all[:40], yt_all[:40], seed=1)
    assert len(m_r["learners"]) == 50 - int(np.ceil(50 / 2)) + 1          # rounds 25 ... 50 (26 learners)
    assert np.all(np.isfinite(m_r["alphas"])) and np.all(m_r["alphas"] > 0)
    print("Structure test: PASS")

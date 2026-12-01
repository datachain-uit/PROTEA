"""TB-HTL v0, CORAL, TrAdaBoost and the K2 metrics on small synthetic arrays."""
import numpy as np

from k2_coral import coral_matrix
from k2_run import SIGMOID, brier_ece, choose_lam_s, f1_gmean_at_prior, tbhtl_fit, tbhtl_logit
from tradaboost import tradaboost_fit, tradaboost_score


def test_tbhtl_large_lambda_keeps_source_model():
    rng = np.random.RandomState(0)
    Xs, Xp = rng.normal(size=(40, 3)), rng.normal(size=(40, 2))
    s = rng.normal(size=40); y = (rng.rand(40) < SIGMOID(s)).astype(float)
    w = tbhtl_fit(Xs, Xp, y, s, lam_s=1e8)
    assert np.allclose(w[1:4], 0, atol=1e-4)                 # shared correction pulled to 0: the offset s(z) dominates
    z = tbhtl_logit(w, Xs, Xp, s)
    assert np.corrcoef(z - s, Xp @ w[4:] + w[0])[0, 1] > 0.99


def test_choose_lambda_tie_rule():
    rng = np.random.RandomState(1)
    Xs, Xp = rng.normal(size=(10, 2)), np.zeros((10, 0))
    y = np.r_[np.ones(2), np.zeros(8)]
    lam, n_ties = choose_lam_s(Xs, Xp, y, np.zeros(10), seed=0)
    assert lam in (0.1, 1, 10, 100, 1e4) and n_ties >= 1


def test_coral_identity_when_domains_match():
    Z = np.random.RandomState(2).normal(size=(500, 4))
    A, gap = coral_matrix(Z, Z)
    assert np.allclose(A, np.eye(4), atol=1e-8) and gap < 1e-10


def test_tradaboost_learns_shared_rule():
    rng = np.random.RandomState(3)
    Xs = rng.normal(size=(400, 3)); ys = (Xs[:, 0] > 0).astype(int)
    Xt = rng.normal(size=(30, 3)); yt = (Xt[:, 0] > 0).astype(int)
    m = tradaboost_fit(Xs, ys, Xt, yt, n_rounds=20, seed=0)
    Xte = rng.normal(size=(300, 3)); score = tradaboost_score(m, Xte)
    assert np.mean((score > 0) == (Xte[:, 0] > 0)) > 0.8


def test_metrics():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 1])
    p = np.linspace(0.9, 0.1, 10)
    b, e = brier_ece(y, p)
    assert np.isclose(b, np.mean((p - y) ** 2)) and 0 <= e <= 1
    f1, gm = f1_gmean_at_prior(y, p, pi_hat=0.3)            # the 3 highest scores (rows 0, 1, 2) are labelled positive
    tp, fp, fn = 1, 2, 2
    assert np.isclose(f1, 2 * tp / (2 * tp + fp + fn))
    assert np.isclose(gm, np.sqrt(tp / (tp + fn) * (5 / 7)))   # specificity: 5 of the 7 negatives below the threshold

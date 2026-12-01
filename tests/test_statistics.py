"""Corrected resampled t test (Nadeau-Bengio), Holm adjustment and MDE, checked against direct formulas."""
import numpy as np
from scipy import stats

from gate0_decision import corrected, holm
import k2_eval


def test_corrected_matches_formula():
    rng = np.random.RandomState(0)
    d = rng.normal(0.01, 0.05, 30)
    mean, lo, hi, p = corrected(d)
    se = np.sqrt(1 / 30 + 0.25) * d.std(ddof=1)
    t = d.mean() / se
    assert np.isclose(mean, d.mean())
    assert np.isclose(hi - lo, 2 * stats.t.ppf(0.975, 29) * se)
    assert np.isclose(p, 2 * stats.t.sf(abs(t), 29))


def test_corrected_is_wider_than_naive():
    d = np.random.RandomState(1).normal(0.02, 0.03, 30)
    _, lo, hi, _ = corrected(d)
    naive = stats.t.ppf(0.975, 29) * d.std(ddof=1) / np.sqrt(30)
    assert (hi - lo) / 2 > naive


def test_holm_known_example():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    # sorted: 0.005*4 = 0.02, 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> monotone: 0.06
    assert np.allclose(holm(p), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(k2_eval.holm(p), holm(p))


def test_mde_formula():
    d = np.random.RandomState(2).normal(0, 0.04, 30)
    mean, lo, hi, p, mde = k2_eval.corrected(d)
    se = np.sqrt(1 / 30 + 0.25) * d.std(ddof=1)
    assert np.isclose(mde, (stats.t.ppf(0.975, 29) + stats.t.ppf(0.80, 29)) * se)

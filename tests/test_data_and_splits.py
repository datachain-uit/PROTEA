"""Loaders, de-duplication, shared concepts and nested split files on synthetic data."""
import numpy as np
import pytest

import synthetic_data
from pairs import LOADERS, PAIRS, concepts
from splits_gate0 import make_splits, test_splits as check_splits


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    return synthetic_data.write_all(str(tmp_path_factory.mktemp("data")))


def test_loaders_and_concepts(paths):
    D = {d: LOADERS[d](p) for d, p in paths.items()}
    for d, (X, y, info) in D.items():
        assert len(X) == len(y) == info["rows"] and set(np.unique(y)) <= {0, 1}
    for pair, P in PAIRS.items():
        cols = None
        for dom in P["domains"]:
            C = concepts(pair, dom, D[dom][0], P["main"])
            assert C.shape[0] == len(D[dom][0])
            cols = cols or list(C.columns)
            assert list(C.columns) == cols          # same concepts, same order in both domains


def test_deduplication(tmp_path):
    import pandas as pd
    d = synthetic_data.hr14999(200)
    d = pd.concat([d, d.iloc[:20]], ignore_index=True)          # 20 exact duplicates
    p = tmp_path / "HR_comma_sep.csv"; d.to_csv(p, index=False)
    X, y, info = LOADERS["C"](str(p))
    assert info["rows_raw"] == 220 and info["rows"] <= 200 and info["dup_removed"] >= 20


def test_nested_splits(paths):
    y = LOADERS["A"](paths["A"])[1]
    sp = make_splits(y, ks=(10, 20, 50), R=3)
    check_splits(sp, y)
    for s in sp:
        assert not set(s["train"]) & set(s["test"])
        assert set(s["k"]["10"]) <= set(s["k"]["20"]) <= set(s["k"]["50"]) <= set(s["train"])
        assert all(y[np.array(s["k"][k])].sum() >= 1 for k in s["k"])
    assert make_splits(y, ks=(10, 20, 50), R=3) == sp       # deterministic

"""
splits_k2.py: split file for K2: the same 30 train/test splits as Gate 0, plus M draws of the k samples per split.

    python src/splits_k2.py --ibm data/WA_Fn-UseC_-HR-Employee-Attrition.csv --out prereg/splits_A_R30_M5.json

Conventions (fixed before the runs):
  - Split r (0-29): stratified 80/20 train/test, random_state = r -> identical to Gate 0.
  - Draw m (0-4) within split r: RandomState(10000 + r) if m = 0 (exactly the k samples of Gate 0),
    RandomState(10000 + 1000*m + r) if m >= 1. Each draw: stratified, nested 10 within 20 within 50 within 100, >= 1 positive.
  - Analysis: average each metric over the M draws within a split before testing (R = 30 paired differences).
"""
import argparse, hashlib, json, os
import numpy as np
from sklearn.model_selection import train_test_split

from splits_gate0 import make_splits, test_splits


def make_splits_M(y, ks=(10, 20, 50, 100), R=30, M=5, test_size=0.2):
    y = np.asarray(y)
    out = []
    for r in range(R):
        tr, te = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y, random_state=r)
        prev, draws = y[tr].mean(), []
        for m in range(M):
            rng = np.random.RandomState(10_000 + r if m == 0 else 10_000 + 1000 * m + r)
            pos, neg = rng.permutation(tr[y[tr] == 1]), rng.permutation(tr[y[tr] == 0])
            d = {}
            for k in ks:
                n_pos = max(1, int(round(k * prev)))
                d[str(k)] = sorted(np.r_[pos[:n_pos], neg[:k - n_pos]].tolist())
            draws.append(d)
        out.append({"rep": r, "train": sorted(tr.tolist()), "test": sorted(te.tolist()), "draws": draws})
    return out


def check(sp, y, R):
    for m in range(len(sp[0]["draws"])):                      # every draw satisfies the same conditions as the Gate 0 split file
        test_splits([{"train": s["train"], "test": s["test"], "k": s["draws"][m]} for s in sp], y)
    g0 = make_splits(y, ks=(10, 20, 50, 100, 200, 500), R=R)  # draw 0 is identical to Gate 0
    for a, b in zip(sp, g0):
        assert a["train"] == b["train"] and a["test"] == b["test"]
        assert all(a["draws"][0][k] == b["k"][k] for k in a["draws"][0])
    return True


if __name__ == "__main__":
    from pairs import load_ibm
    ap = argparse.ArgumentParser()
    ap.add_argument("--ibm", required=True)
    ap.add_argument("--out", default="prereg/splits_A_R30_M5.json")
    ap.add_argument("--R", type=int, default=30); ap.add_argument("--M", type=int, default=5)
    a = ap.parse_args()
    y = load_ibm(a.ibm)[1]
    sp = make_splits_M(y, R=a.R, M=a.M)
    check(sp, y, a.R)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    s = json.dumps(sp)
    open(a.out, "w").write(s)
    print(f"Saved {a.out}: R = {a.R}, M = {a.M}; draw 0 identical to Gate 0; sha256 = {hashlib.sha256(s.encode()).hexdigest()}")

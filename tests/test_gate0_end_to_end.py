"""Runs the Gate 0 pipeline end to end on synthetic data (2 splits, CPU methods) and applies the decision rule."""
import os, subprocess, sys

import pandas as pd
import pytest

import synthetic_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_gate0_pair_and_decision(tmp_path):
    paths = synthetic_data.write_all(str(tmp_path / "data"))
    out = tmp_path / "gate0_AC"
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    cmd = [sys.executable, os.path.join(ROOT, "src", "gate0_pair.py"), "--pair", "AC", "--R", "2", "--out", str(out),
           "--data", f"A={paths['A']}", f"C={paths['C']}"]
    subprocess.run(cmd, check=True, cwd=tmp_path, env=env, capture_output=True, text=True)
    res = [f for f in os.listdir(out) if f.startswith("results_gate0_AC_")]
    assert res
    r = pd.read_csv(out / res[0])
    assert r.pr_auc.between(0, 1).all() and r.auc_roc.between(0, 1).all()
    assert {"ZS", "LR", "RF", "XGB", "CAT", "STACK", "RANKAVG_RF", "ANCHOR_LR", "DAUME_LR"} <= set(r.method)
    subprocess.run([sys.executable, os.path.join(ROOT, "src", "gate0_decision.py"), str(out), "AC"], check=True, cwd=tmp_path, env=env,
                   capture_output=True, text=True)
    concl = (out / "gate0_conclusion.txt").read_text()
    assert "A:" in concl and "C:" in concl

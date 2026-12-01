"""
gate0_pair.py: Gate 0 for any domain pair (generalises gate0_ab.py; for pair AB both give identical results).

    python src/gate0_pair.py --pair AC --data A=data/WA_Fn-UseC_-HR-Employee-Attrition.csv C=data/HR_comma_sep.csv
    python src/gate0_pair.py --pair AD --data A=... D=data/turnover.csv --only TabPFN --device cuda   # on a Colab GPU
    python src/gate0_pair.py --pair AB --data A=... B=data/aug_train.csv --only RANKAVG_RF RANKAVG_RF_SHUF --suffix rankrf

Methods are those of gate0_ab.py (target-only: LR, RF, XGB, CAT, STACK, TabPFN; transfer: ZS, STK_LR, STK_XGB, OFF_XGB,
DAUME_LR, RANKAVG, ANCHOR_LR; controls with suffix _SHUF), plus RANKAVG_RF: a rank average of target-only Random Forest
and the source score, with w chosen by cross-validation on the k samples (out-of-fold RF scores).

Protocol: R = 30 shared splits (splits_gate0.py); nested, stratified k samples with >= 1 positive; fixed default
hyperparameters for every k (no tuning in Gate 0); preprocessing fitted on the k samples; the target-side C1 alignment is
fitted on the features (no labels) of the target training part. --tie neutral selects the tie rule of K2 for the
RANKAVG weights (sensitivity analysis); the Gate 0 default is "first".
"""
import argparse, hashlib, json, os, time, warnings
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

from hr_data import full_features
from pairs import LOADERS, PAIRS, concepts, parse_data_args
from splits_gate0 import make_splits, test_splits
from zero_shot_pair import Enc

warnings.filterwarnings("ignore")

CFG = dict(R=30, ks=[10, 20, 50, 100, 200, 500], full=True, concept_set="canon4", source_model="LR(C=1) + C1 rank",
           LR=dict(C=1.0, max_iter=3000), RF=dict(n_estimators=300),
           XGB=dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8),
           TabPFN=dict(version="v2", n_estimators=4, max_train=10000),
           CAT=dict(iterations=500, depth=6, learning_rate=0.05), STACK=dict(base=["LR", "RF", "XGB"], meta="LR", cv="min(5, n_pos, n_neg); 3 when k = all"),
           RANKAVG=dict(grid=[0, 0.25, 0.5, 0.75, 1.0]), ANCHOR=dict(lam=1.0), SHUF_seed=0)
TARGET_ONLY = ["LR", "RF", "XGB", "CAT", "STACK", "TabPFN"]
TRANSFER = ["ZS", "STK_LR", "STK_XGB", "OFF_XGB", "DAUME_LR", "RANKAVG", "ANCHOR_LR", "RANKAVG_RF"]
CONTROL = ["ZS_SHUF", "STK_LR_SHUF", "RANKAVG_SHUF", "ANCHOR_LR_SHUF", "RANKAVG_RF_SHUF"]


def xgb(seed):
    return XGBClassifier(**CFG["XGB"], eval_metric="logloss", n_jobs=2, random_state=seed, verbosity=0)


def cat_model(seed):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(**CFG["CAT"], verbose=0, random_seed=seed, thread_count=2, allow_writing_files=False)


def stack_model(seed, ytr, full):
    from sklearn.ensemble import StackingClassifier
    from sklearn.model_selection import StratifiedKFold
    n_pos, n_neg = int(ytr.sum()), int(len(ytr) - ytr.sum())
    cv = 3 if full else min(5, n_pos, n_neg)
    if cv < 2:
        return None
    base = [("lr", LogisticRegression(**CFG["LR"])), ("rf", RandomForestClassifier(**CFG["RF"], n_jobs=-1, random_state=seed)),
            ("xgb", xgb(seed))]
    return StackingClassifier(base, final_estimator=LogisticRegression(**CFG["LR"]),
                              cv=StratifiedKFold(cv, shuffle=True, random_state=seed), stack_method="predict_proba", n_jobs=1)


TIE_RULE = "first"          # "first": as reported for Gate 0 (tie -> smallest w, w = 0 drops the source); "neutral": tie -> w closest to 0.5
LAST_N_TIED = 0             # number of w values sharing the best score in the last selection (only to report tie rates)


def pick_w(score, grid):
    global LAST_N_TIED
    best = max(score)
    LAST_N_TIED = sum(v == best for v in score)
    if TIE_RULE == "first":
        return grid[int(np.argmax(score))]
    return min([w for w, v in zip(grid, score) if v == best], key=lambda w: (abs(w - 0.5), w))


def _rank(v):
    return pd.Series(v).rank(pct=True).to_numpy()


def rankavg_scores(Ftr, ytr, Fte, s_tr, s_te, seed):
    """Choose w by stratified cross-validation on the k samples (out-of-fold LR scores), then mix ranks on the test set."""
    from sklearn.model_selection import StratifiedKFold
    n_pos, n_neg = int(ytr.sum()), int(len(ytr) - ytr.sum())
    cv = min(5, n_pos, n_neg)
    grid = CFG["RANKAVG"]["grid"]
    if cv >= 2:
        oof = np.zeros(len(ytr)); fold_id = np.zeros(len(ytr), int)
        for f, (a_, b_) in enumerate(StratifiedKFold(cv, shuffle=True, random_state=seed).split(Ftr, ytr)):
            oof[b_] = LogisticRegression(**CFG["LR"]).fit(Ftr[a_], ytr[a_]).decision_function(Ftr[b_]); fold_id[b_] = f
        score = []
        for w in grid:
            aps = []
            for f in range(cv):
                mk = fold_id == f
                if 0 < ytr[mk].sum() < mk.sum():
                    aps.append(average_precision_score(ytr[mk], w * _rank(s_tr[mk]) + (1 - w) * _rank(oof[mk])))
            score.append(np.mean(aps) if aps else -1)
        w = pick_w(score, grid)
    else:
        w = 0.5
    lr = LogisticRegression(**CFG["LR"]).fit(Ftr, ytr).decision_function(Fte)
    return w * _rank(s_te) + (1 - w) * _rank(lr), w


def rankavg_rf(Ftr, ytr, Fte, scores, tr, te, seed):
    """Rank average of target-only Random Forest and the source score (variant from the supervisor's pilot);
    w chosen by stratified cross-validation on the k samples (out-of-fold RF scores). scores: {suffix: source score on every target row}."""
    from sklearn.model_selection import StratifiedKFold
    n_pos, n_neg = int(ytr.sum()), int(len(ytr) - ytr.sum())
    cv = min(3 if len(ytr) > 1000 else 5, n_pos, n_neg)
    grid = CFG["RANKAVG"]["grid"]
    rf = lambda: RandomForestClassifier(**CFG["RF"], n_jobs=-1, random_state=seed)
    out = {}
    if cv >= 2:
        oof = np.zeros(len(ytr)); fold_id = np.zeros(len(ytr), int)
        for f, (a_, b_) in enumerate(StratifiedKFold(cv, shuffle=True, random_state=seed).split(Ftr, ytr)):
            oof[b_] = rf().fit(Ftr[a_], ytr[a_]).predict_proba(Ftr[b_])[:, 1]; fold_id[b_] = f
    final = rf().fit(Ftr, ytr).predict_proba(Fte)[:, 1]
    for sfx, sc in scores.items():
        s_tr, s_te = sc[tr], sc[te]
        if cv >= 2:
            score = []
            for w in grid:
                aps = [average_precision_score(ytr[fold_id == f], w * _rank(s_tr[fold_id == f]) + (1 - w) * _rank(oof[fold_id == f]))
                       for f in range(cv) if 0 < ytr[fold_id == f].sum() < (fold_id == f).sum()]
                score.append(np.mean(aps) if aps else -1)
            w = pick_w(score, grid)
        else:
            w = 0.5
        out[sfx] = (w * _rank(s_te) + (1 - w) * _rank(final), w)
    return out


def anchor_lr(Xtr, ytr, off_tr, Xte, off_te, lam):
    """LR with offset = source logit; minimise log-loss + lam/2*||delta||^2 (intercept not penalised)."""
    from scipy.optimize import minimize
    n, d = Xtr.shape

    def f(theta):
        b, w = theta[0], theta[1:]
        z = off_tr + b + Xtr @ w
        loss = np.sum(np.logaddexp(0, z) - ytr * z) + 0.5 * lam * w @ w
        g = 1 / (1 + np.exp(-z)) - ytr
        return loss, np.r_[g.sum(), Xtr.T @ g + lam * w]
    th = minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", options=dict(maxiter=500)).x
    return off_te + th[0] + Xte @ th[1:]


def onehot_pre(X, cat):
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer([("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                              ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])


def ordinal_pre(X, cat):
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer([("n", "passthrough", num),
                              ("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat)])


def make_tabpfn(device, seed):
    from tabpfn import TabPFNClassifier
    try:                                    # tabpfn >= 2.2: select the v2 weights explicitly
        from tabpfn.constants import ModelVersion
        return TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=device, random_state=seed,
                                                           n_estimators=CFG["TabPFN"]["n_estimators"])
    except Exception:                       # tabpfn 2.0.x - 2.1.x: v2 is the default
        return TabPFNClassifier(device=device, random_state=seed, n_estimators=CFG["TabPFN"]["n_estimators"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True, choices=list(PAIRS))
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--R", type=int, default=CFG["R"])
    ap.add_argument("--only", nargs="*", default=None, help="run only these methods (e.g. TabPFN)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--cset", default=None, help="concept set (default: the main set of the pair)")
    ap.add_argument("--suffix", default=None, help="suffix of the results file name")
    ap.add_argument("--tie", default="first", choices=["first", "neutral"], help="tie rule when choosing w (sensitivity analysis)")
    a = ap.parse_args()
    global TIE_RULE
    TIE_RULE = a.tie
    CFG["R"] = a.R
    P = PAIRS[a.pair]; d1, d2 = P["domains"]; paths = parse_data_args(a.data)
    cset = a.cset or P["main"]
    CFG["concept_set"] = cset
    a.out = a.out or (f"results/gate0/{a.pair}" if cset == P["main"] else f"results/gate0/{a.pair}_{cset}")
    a.targets = a.targets or [d1, d2]
    tag = hashlib.md5(json.dumps(dict(CFG, pair=a.pair), sort_keys=True).encode()).hexdigest()[:8]
    methods = a.only or [m for m in TARGET_ONLY + TRANSFER if m != "TabPFN"]
    suffix = a.suffix or ("_".join(methods) if a.only else "cpu")
    if a.tie != "first":
        suffix += "_tie_" + a.tie
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(CFG, pair=a.pair, methods=methods, cfg=tag), open(f"{a.out}/config_gate0_{a.pair}_{tag}.json", "w"), indent=1, ensure_ascii=False)

    D, INFO = {}, {}
    for d in (d1, d2):
        X_, y_, info_ = LOADERS[d](paths[d]); D[d] = (X_, y_); INFO[d] = info_
        print(d, info_, flush=True)
    print("pair:", a.pair, "| cfg:", tag, "| methods:", methods, flush=True)
    SP = {d: make_splits(D[d][1], ks=tuple(CFG["ks"]), R=a.R) for d in D}
    for d in D:
        test_splits(SP[d], D[d][1])
        json.dump(SP[d], open(f"{a.out}/splits_{d}_R{a.R}.json", "w"))
    CAN = {d: concepts(a.pair, d, D[d][0], cset) for d in D}
    FULL = {d: full_features(D[d][0]) for d in D}

    rows, preds, t0 = [], [], time.time()
    out_csv = f"{a.out}/results_gate0_{a.pair}_{tag}_{suffix}.csv"

    def record(tgt, method, k, rep, te, score):
        y = D[tgt][1][te]
        rows.append(dict(pair=a.pair, target=tgt, method=method, family="transfer" if method in TRANSFER else "control" if method in CONTROL else "target_only",
                         k=k, rep=rep, auc_roc=roc_auc_score(y, score), pr_auc=average_precision_score(y, score),
                         n_test=len(te), pos_rate_test=y.mean(), cfg=tag))
        preds.append(pd.DataFrame(dict(target=tgt, method=method, k=k, rep=rep, id=te, y_true=y, y_score=np.round(score, 5))))

    for tgt in a.targets:
        src = d2 if tgt == d1 else d1
        X, cat = FULL[tgt]; y = D[tgt][1]
        Cs, Ct = CAN[src], CAN[tgt]
        # source model: fixed for every split (uses only the source domain)
        enc_s = Enc("rank", P["binary"]); Zs = enc_s.fit_source(Cs)
        src_lr = LogisticRegression(**CFG["LR"]).fit(Zs, D[src][1])
        y_shuf = np.random.RandomState(CFG["SHUF_seed"]).permutation(D[src][1])
        src_shuf = LogisticRegression(**CFG["LR"]).fit(Zs, y_shuf)              # control: shuffled source labels
        for rep in range(a.R):
            sp = SP[tgt][rep]
            tr_all, te = np.array(sp["train"]), np.array(sp["test"])
            # target-side C1: fitted on the features of the training part (no labels)
            enc_t = Enc("rank", P["binary"]); enc_t.fit_source(Ct.iloc[tr_all])
            Zt_all = enc_t.src.transform(Ct)                       # every target row, on the source scale
            s_all = src_lr.decision_function(Zt_all)                # source-model logit
            sh_all = src_shuf.decision_function(Zt_all)
            if "ZS" in methods:
                record(tgt, "ZS", "zero", rep, te, s_all[te])
            if "ZS_SHUF" in methods:
                record(tgt, "ZS_SHUF", "zero", rep, te, sh_all[te])
            ks = [str(k) for k in CFG["ks"] if str(k) in sp["k"]] + (["full"] if CFG["full"] else [])
            for k in ks:
                tr = tr_all if k == "full" else np.array(sp["k"][k])
                ytr = y[tr]
                need_oh = (set(TARGET_ONLY + TRANSFER + CONTROL) - {"TabPFN", "ZS", "ZS_SHUF"}) & set(methods)
                if need_oh:
                    pre = onehot_pre(X, cat).fit(X.iloc[tr])
                    Ftr, Fte = pre.transform(X.iloc[tr]), pre.transform(X.iloc[te])
                if "LR" in methods:
                    record(tgt, "LR", k, rep, te, LogisticRegression(**CFG["LR"]).fit(Ftr, ytr).predict_proba(Fte)[:, 1])
                if "RF" in methods:
                    m = RandomForestClassifier(**CFG["RF"], n_jobs=-1, random_state=rep).fit(Ftr, ytr)
                    record(tgt, "RF", k, rep, te, m.predict_proba(Fte)[:, 1])
                if "XGB" in methods:
                    record(tgt, "XGB", k, rep, te, xgb(rep).fit(Ftr, ytr).predict_proba(Fte)[:, 1])
                if "CAT" in methods:
                    record(tgt, "CAT", k, rep, te, cat_model(rep).fit(Ftr, ytr).predict_proba(Fte)[:, 1])
                if "STACK" in methods:
                    m = stack_model(rep, ytr, k == "full")
                    if m is not None:
                        record(tgt, "STACK", k, rep, te, m.fit(Ftr, ytr).predict_proba(Fte)[:, 1])
                if {"RANKAVG_RF", "RANKAVG_RF_SHUF"} & set(methods):
                    want = {sfx: sc for sfx, sc in (("", s_all), ("_SHUF", sh_all)) if "RANKAVG_RF" + sfx in methods}
                    for sfx, (v, w) in rankavg_rf(Ftr, ytr, Fte, want, tr, te, rep).items():
                        record(tgt, "RANKAVG_RF" + sfx, k, rep, te, v); rows[-1]["w"] = w
                for sfx, sc_all in (("", s_all), ("_SHUF", sh_all)):
                    if "RANKAVG" + sfx in methods:
                        v, w = rankavg_scores(Ftr, ytr, Fte, sc_all[tr], sc_all[te], rep)
                        record(tgt, "RANKAVG" + sfx, k, rep, te, v); rows[-1]["w"] = w
                    if "ANCHOR_LR" + sfx in methods:
                        Xa_tr, Xa_te = np.c_[Zt_all[tr], Ftr], np.c_[Zt_all[te], Fte]
                        record(tgt, "ANCHOR_LR" + sfx, k, rep, te,
                               anchor_lr(Xa_tr, ytr, sc_all[tr], Xa_te, sc_all[te], CFG["ANCHOR"]["lam"]))
                    if "STK_LR" + sfx in methods and sfx:
                        sc = StandardScaler().fit(sc_all[tr, None])
                        m = LogisticRegression(**CFG["LR"]).fit(np.c_[Ftr, sc.transform(sc_all[tr, None])], ytr)
                        record(tgt, "STK_LR_SHUF", k, rep, te, m.predict_proba(np.c_[Fte, sc.transform(sc_all[te, None])])[:, 1])
                if "TabPFN" in methods and not (k == "full" and len(tr) > CFG["TabPFN"]["max_train"]):
                    op = ordinal_pre(X, cat).fit(X.iloc[tr])
                    m = make_tabpfn(a.device, rep).fit(op.transform(X.iloc[tr]), ytr)
                    record(tgt, "TabPFN", k, rep, te, m.predict_proba(op.transform(X.iloc[te]))[:, 1])
                if {"STK_LR", "STK_XGB"} & set(methods):
                    sc = StandardScaler().fit(s_all[tr, None])
                    Str, Ste = np.c_[Ftr, sc.transform(s_all[tr, None])], np.c_[Fte, sc.transform(s_all[te, None])]
                    if "STK_LR" in methods:
                        record(tgt, "STK_LR", k, rep, te, LogisticRegression(**CFG["LR"]).fit(Str, ytr).predict_proba(Ste)[:, 1])
                    if "STK_XGB" in methods:
                        record(tgt, "STK_XGB", k, rep, te, xgb(rep).fit(Str, ytr).predict_proba(Ste)[:, 1])
                if "OFF_XGB" in methods:
                    m = xgb(rep).fit(Ftr, ytr, base_margin=s_all[tr])
                    record(tgt, "OFF_XGB", k, rep, te, m.predict(Fte, output_margin=True, base_margin=s_all[te]))
                if "DAUME_LR" in methods:
                    zt_tr, zt_te = Zt_all[tr], Zt_all[te]; ps = Ftr.shape[1]; c = Zs.shape[1]
                    Xs_aug = np.c_[Zs, Zs, np.zeros((len(Zs), c)), np.zeros((len(Zs), ps))]
                    Xt_aug = np.c_[zt_tr, np.zeros_like(zt_tr), zt_tr, Ftr]
                    Xte_aug = np.c_[zt_te, np.zeros_like(zt_te), zt_te, Fte]
                    m = LogisticRegression(**CFG["LR"]).fit(np.r_[Xs_aug, Xt_aug], np.r_[D[src][1], ytr])
                    record(tgt, "DAUME_LR", k, rep, te, m.predict_proba(Xte_aug)[:, 1])
            print(f"  [{a.pair}] target {tgt} split {rep} done ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out_csv, index=False)          # saved incrementally so a lost session keeps the results

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    pd.concat(preds).to_csv(out_csv.replace("results_", "predictions_").replace(".csv", ".csv.gz"), index=False, compression="gzip")
    print("Saved", len(rows), "rows to", out_csv)


if __name__ == "__main__":
    main()

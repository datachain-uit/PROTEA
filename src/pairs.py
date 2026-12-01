"""
pairs.py: data domains and domain pairs.

Domains
  A  IBM HR Analytics Employee Attrition & Performance - label Attrition (left); fictional data, 1,470 rows
  B  HR Analytics: Job Change of Data Scientists      - label target (intention to change jobs); training-course candidates, 19,158 rows
  C  HR Analytics (HR_comma_sep.csv)                  - label left (left); simulated data, 14,999 rows
  D  Employee turnover (E. Babushkin)                  - label event (left, censored); real data, 1,129 rows

Pairs
  AB  different label semantics (behaviour vs intention); 4 shared concepts (+ tenure)
  AC  same label semantics; several shared concepts (satisfaction, evaluation, tenure, promotion, pay; + overtime, department)
  AD  same label semantics, D is real data; 3 shared concepts (gender, age, tenure; + profession group)

Each pair declares: its concept sets (the main set is used in Gate 0), binary columns (not rescaled),
and a learning-free reference rule (column, sign).
"""
import numpy as np
import pandas as pd

from hr_data import canonical, load_ibm, load_jobchange


# --------------------------------------------------------------------------- loading domains C and D
def _dedup(d, label):
    feats = [c for c in d.columns if c != label]
    n_raw = len(d)
    dup = d.duplicated(subset=feats, keep=False)
    conflict = int((d[dup].groupby(feats, dropna=False)[label].nunique() > 1).sum()) if dup.any() else 0
    d = d.drop_duplicates(subset=feats, keep="first").reset_index(drop=True)
    return d, {"rows_raw": n_raw, "dup_removed": n_raw - len(d), "conflict_groups": conflict}


def load_hr14999(path):
    d = pd.read_csv(path)
    d.columns = [c.strip() for c in d.columns]
    d = d.rename(columns={"sales": "Department", "average_montly_hours": "average_monthly_hours"})
    d["left"] = d["left"].astype(int)
    d, info = _dedup(d, "left")                      # protocol: remove duplicate rows before splitting
    y = d["left"].to_numpy()
    X = d.drop(columns=["left"])
    info.update(rows=len(d), pos=int(y.sum()))
    return X, y, info


def load_babushkin(path):
    for enc in ("utf-8", "latin-1"):
        try:
            d = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    for c in d.columns:
        if not pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].astype(str).str.strip()
    d["event"] = d["event"].astype(int)
    d, info = _dedup(d, "event")
    # The same person is recorded several times (identical in every column except the 5 personality scores,
    # always with the same label): keep one record per person to avoid leakage between train and test.
    psy = ["extraversion", "independ", "selfcontrol", "anxiety", "novator"]
    key = [c for c in d.columns if c not in psy + ["event"]]
    n0 = len(d)
    d = d.drop_duplicates(subset=key, keep="first").reset_index(drop=True)
    info["person_dup_removed"] = n0 - len(d)
    y = d["event"].to_numpy()
    X = d.drop(columns=["event"])
    info.update(rows=len(d), pos=int(y.sum()))
    return X, y, info


LOADERS = {"A": load_ibm, "B": load_jobchange, "C": load_hr14999, "D": load_babushkin}
NAMES = {"A": "IBM HR (attrition, fictional)", "B": "Job Change (intention to change jobs)",
         "C": "HR Analytics 14,999 (attrition, simulated)", "D": "Employee turnover - Babushkin (attrition, real data)"}
SHORT = {"A": "IBM", "B": "Job Change", "C": "HR 14,999", "D": "Babushkin"}


def detect_domain(columns):
    """Detect the domain from its column names (used in the Colab notebook)."""
    cols = set(c.strip().lstrip("\ufeff") for c in columns)
    if {"Attrition", "TotalWorkingYears"} <= cols:
        return "A"
    if "enrollee_id" in cols and ({"target", "job_chnge"} & cols):
        return "B"
    if {"satisfaction_level", "left"} <= cols:
        return "C"
    if {"stag", "event"} <= cols:
        return "D"
    return None


# --------------------------------------------------------------------------- shared concepts per pair
def _ab(X, dom, cset):
    out = canonical(X, dom, with_tenure=(cset == "canon5"))
    return out


def _ac(X, dom, cset):
    out = pd.DataFrame(index=X.index)
    if dom == "A":
        out["satisfaction"] = X["JobSatisfaction"].astype(float)                    # 1-4
        out["evaluation"] = X["PerformanceRating"].astype(float)                    # 3-4
        out["tenure"] = X["YearsAtCompany"].astype(float)                           # years
        out["promoted_5y"] = (X["YearsSinceLastPromotion"] <= 5).astype(float)      # approximates "promoted within 5 years"
        out["pay"] = X["MonthlyIncome"].astype(float)                               # monthly income (scale differs from C)
        if cset == "ext":
            out["overtime"] = (X["OverTime"].astype(str) == "Yes").astype(float)
            out["dept_sales"] = (X["Department"] == "Sales").astype(float)
            out["dept_hr"] = (X["Department"] == "Human Resources").astype(float)
    else:
        out["satisfaction"] = X["satisfaction_level"].astype(float)                 # 0-1
        out["evaluation"] = X["last_evaluation"].astype(float)                      # 0-1
        out["tenure"] = X["time_spend_company"].astype(float)                       # years
        out["promoted_5y"] = X["promotion_last_5years"].astype(float)
        out["pay"] = X["salary"].map({"low": 0, "medium": 1, "high": 2}).astype(float)  # salary band
        if cset == "ext":
            out["overtime"] = (X["average_monthly_hours"] > 200).astype(float)      # > 200 hours/month ~ overtime
            out["dept_sales"] = (X["Department"] == "sales").astype(float)
            out["dept_hr"] = (X["Department"] == "hr").astype(float)
    if cset == "consistent":
        # Secondary analysis (chosen AFTER seeing labels): drop tenure because its direction is opposite in A (AUC 0.35) and C (0.69)
        out = out.drop(columns=["tenure"])
    return out


def _ad(X, dom, cset):
    out = pd.DataFrame(index=X.index)
    if dom == "A":
        out["male"] = (X["Gender"].astype(str) == "Male").astype(float)
        out["age"] = X["Age"].astype(float)
        out["tenure"] = X["YearsAtCompany"].clip(upper=15).astype(float)            # D maximum ~ 15 years
        if cset == "ext":
            out["prof_hr"] = (X["Department"] == "Human Resources").astype(float)
            out["prof_sales"] = (X["Department"] == "Sales").astype(float)
    else:
        out["male"] = (X["gender"] == "m").astype(float)
        out["age"] = X["age"].astype(float)
        out["tenure"] = (X["stag"] / 12).clip(upper=15).astype(float)               # stag is in months
        if cset == "ext":
            out["prof_hr"] = (X["profession"] == "HR").astype(float)
            out["prof_sales"] = (X["profession"] == "Sales").astype(float)
    return out


PAIRS = {
    "AB": dict(domains=("A", "B"), fn=_ab, sets=["canon4", "canon5"], main="canon4",
               binary=["male", "gender_other_missing"], rule=("experience", -1), label_semantics="different (behaviour vs intention)"),
    "AC": dict(domains=("A", "C"), fn=_ac, sets=["core", "consistent", "ext"], main="core",
               binary=["promoted_5y", "overtime", "dept_sales", "dept_hr"], rule=("satisfaction", -1),
               label_semantics="same (behaviour vs behaviour)"),
    "AD": dict(domains=("A", "D"), fn=_ad, sets=["core", "ext"], main="core",
               binary=["male", "prof_hr", "prof_sales"], rule=("tenure", -1), label_semantics="same (behaviour vs behaviour)"),
}


def concepts(pair, dom, X, cset):
    return PAIRS[pair]["fn"](X, dom, cset)


def parse_data_args(items):
    """['A=path', 'D=path'] -> {'A': 'path', 'D': 'path'}"""
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        out[k.strip().upper()] = v
    return out

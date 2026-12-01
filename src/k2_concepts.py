"""
k2_concepts.py: build the concept lists of schema levels L0 and L1 for scenario K2.

    python src/k2_concepts.py --ibm data/WA_Fn-UseC_-HR-Employee-Attrition.csv --out prereg/k2_concepts.json

Rule (fixed before running K2, not chosen by performance):
  Target A (IBM); sources B (Job Change) and C (HR 14,999), each source run separately.
  - Concept = an IBM column (or one value of a categorical column) that appears in the mapping table of at least one pair in pairs.py.
  - A concept is "present in" dataset X if the mapping table A <-> X has it (in any concept set of the pair, except the
    "consistent" set, which was chosen after looking at labels).
  - L0(source): exactly the registered MAIN concept set of pair A <-> source (B: the 4 concepts of canon4; C: the 5
                concepts of core, including the reversed tenure).
  - L1        : concepts present in at least 2 of the 4 public datasets (A, B, C, D). The target sees only the matching IBM columns.
                Shared part with the source at L1 = every concept of pair A <-> source that lies in L1.
  - L2        : all features (the Gate 0 setting, used as a reference, not rerun).
  Target-only models see only the IBM columns of the schema level being considered.
"""
import argparse, hashlib, json, os
import pandas as pd

from pairs import PAIRS, concepts, load_ibm

# Original IBM column of each concept (key used to count the datasets that have the concept)
A_KEY = {"male": "Gender", "gender_other_missing": "Gender", "education": "Education", "experience": "TotalWorkingYears",
         "training": "TrainingTimesLastYear", "tenure": "YearsAtCompany", "satisfaction": "JobSatisfaction",
         "evaluation": "PerformanceRating", "promoted_5y": "YearsSinceLastPromotion", "pay": "MonthlyIncome",
         "overtime": "OverTime", "dept_sales": "Department=Sales", "prof_sales": "Department=Sales",
         "dept_hr": "Department=Human Resources", "prof_hr": "Department=Human Resources", "age": "Age"}
SKIP_SETS = {"consistent"}


def raw_col(key):
    return key.split("=")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ibm", required=True)
    ap.add_argument("--out", default="prereg/k2_concepts.json")
    a = ap.parse_args()
    XA = load_ibm(a.ibm)[0]

    # concepts of each pair, per concept set (computed with the mapping functions of pairs.py)
    sets = {}
    for pair, P in PAIRS.items():
        other = [d for d in P["domains"] if d != "A"][0]
        sets[other] = {cs: list(concepts(pair, "A", XA, cs).columns) for cs in P["sets"] if cs not in SKIP_SETS}
        sets[other]["_main"] = P["main"]
    unknown = {c for o in sets.values() for cs, cols in o.items() if cs != "_main" for c in cols} - set(A_KEY)
    assert not unknown, f"missing IBM key for: {unknown}"

    # number of datasets that have each concept key
    have = {}
    for other, o in sets.items():
        for cs, cols in o.items():
            if cs == "_main":
                continue
            for c in cols:
                have.setdefault(A_KEY[c], {"A"}).add(other)
    L1_keys = sorted(k for k, ds in have.items() if len(ds) >= 2)
    L1_cols = sorted({raw_col(k) for k in L1_keys})
    only_D = sorted(k for k in L1_keys if have[k] == {"A", "D"})

    out = dict(rule=__doc__.split("Rule")[1].strip(), target="A", sources={}, L1_ibm_columns=L1_cols,
               L1_keys=L1_keys, datasets_with_key={k: sorted(v) for k, v in sorted(have.items())},
               L1_only_via_D=only_D, note_D="Babushkin (D) is exploratory; the keys present only thanks to D are listed in L1_only_via_D")
    for src in ["B", "C"]:
        o = sets[src]
        main = o[o["_main"]]
        allc = sorted({c for cs, cols in o.items() if cs != "_main" for c in cols}, key=lambda c: list(A_KEY).index(c))
        l1_shared = [c for c in allc if A_KEY[c] in L1_keys]
        out["sources"][src] = dict(
            L0=dict(shared_concepts=main, target_ibm_columns=sorted({raw_col(A_KEY[c]) for c in main})),
            L1=dict(shared_concepts=l1_shared, target_ibm_columns=L1_cols),
            L2=dict(note="all IBM features - the Gate 0 setting (results/gate0/AB, results/gate0/AC), not rerun"))
    s = json.dumps(out, ensure_ascii=False, indent=1, sort_keys=False)
    out["sha256_8"] = hashlib.sha256(s.encode()).hexdigest()[:8]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rule"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

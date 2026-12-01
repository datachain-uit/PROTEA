"""Compare the HR 14,999 file used in this project with the public version giripujar/hr-analytics (deviation list,
entry 54). Data-provenance check: no models are run and no data file is modified. Neither data file is in this repository.
    python src/compare_hr14999.py --used <file used, SHA-256 2510e274...> --public <HR_comma_sep.csv from giripujar>
Steps:
1. Byte level: size, SHA-256, BOM, line endings, quotes, first differing byte, header line.
2. Read both as tables of strings (spelling kept): rows, columns, column names; column sales of the file used is taken as
   column Department.
3. Row order: rows equal at the same position; rows that can be matched ignoring order (as a multiset, on the strings
   and on the numeric values).
4. Every cell in the original order: number of differing cells per column, 3 examples (row, value in both files); for
   numeric columns, also compared after parsing as numbers.
5. De-duplication with exactly pairs.load_hr14999 on both files: rows, positives, positive rate (Table 2: 11,991 rows, 16.60%).
Writes results/data_summary/hr14999_vs_giripujar.json (summary) and hr14999_vs_giripujar_by_column.csv (per column).
"""
import argparse, hashlib, json, os, platform, subprocess, sys
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from pairs import load_hr14999  # noqa: E402

OUT = "results/data_summary"
RENAME = {"sales": "Department"}


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
        return dict(git_head=head or None, git_dirty=bool(st.stdout.strip()), git_status=st.stdout.strip())
    except OSError:
        return dict(git_head=None, git_dirty=None, git_status=None)


def byte_level(path):
    b = open(path, "rb").read()
    crlf = b.count(b"\r\n")
    try:
        b.decode("utf-8"); utf8 = True
    except UnicodeDecodeError:
        utf8 = False
    return dict(size_bytes=len(b), sha256=hashlib.sha256(b).hexdigest(), bom_utf8=b.startswith(b"\xef\xbb\xbf"),
                decodes_as_utf8=utf8, n_CRLF=crlf, n_LF_only=b.count(b"\n") - crlf, n_CR_only=b.count(b"\r") - crlf,
                ends_with_newline=b.endswith(b"\n"), n_double_quotes=b.count(b'"'),
                header_line=b.split(b"\n", 1)[0].decode("utf-8", "replace").rstrip("\r")), b


def read_strings(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    d.columns = [c.strip() for c in d.columns]
    return d.rename(columns=RENAME)


def is_numeric(s):
    return pd.to_numeric(s, errors="coerce").notna().all()


def compare_cells(a, b, label):
    rows = []
    for c in a.columns:
        sa, sb = a[c].reset_index(drop=True), b[c].reset_index(drop=True)
        diff_str = sa != sb
        r = dict(comparison=label, column=c, numeric_column=bool(is_numeric(sa) and is_numeric(sb)), n_cells_differing_as_text=int(diff_str.sum()))
        if r["numeric_column"]:
            na, nb = pd.to_numeric(sa), pd.to_numeric(sb)
            r["n_cells_differing_as_number"] = int((na != nb).sum())
            r["n_cells_differing_only_in_spelling"] = int((diff_str & (na == nb)).sum())
        ex = [f"row {i}: {sa[i]!r} | {sb[i]!r}" for i in np.flatnonzero(diff_str.to_numpy())[:3]]
        r["examples"] = " ; ".join(ex)
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--used", required=True, help="HR_comma_sep.csv used in this project (SHA-256 2510e274...)")
    ap.add_argument("--public", required=True, help="HR_comma_sep.csv downloaded from kaggle.com/datasets/giripujar/hr-analytics")
    a = ap.parse_args()

    res = dict(purpose="Compare the HR 14,999 file used with the giripujar version (deviation list, entry 54)")
    (bu, raw_u), (bp, raw_p) = byte_level(a.used), byte_level(a.public)
    res["bytes_used"], res["bytes_public"] = bu, bp
    n = min(len(raw_u), len(raw_p))
    diff = np.flatnonzero(np.frombuffer(raw_u[:n], np.uint8) != np.frombuffer(raw_p[:n], np.uint8))
    res["first_differing_byte"] = int(diff[0]) if len(diff) else (None if len(raw_u) == len(raw_p) else n)

    A, B = read_strings(a.used), read_strings(a.public)
    res["table_used"] = dict(n_rows=len(A), n_columns=A.shape[1], column_names_after_renaming=list(A.columns))
    res["table_public"] = dict(n_rows=len(B), n_columns=B.shape[1], column_names=list(B.columns))
    res["same_column_names_after_renaming"] = list(A.columns) == list(B.columns)
    rows = []
    if res["same_column_names_after_renaming"] and len(A) == len(B):
        rows += compare_cells(A, B, "original_order")
        res["n_rows_equal_at_same_position"] = int((A.values == B.values).all(axis=1).sum())
        res["same_order_and_content"] = res["n_rows_equal_at_same_position"] == len(A)
        # compare as multisets (order ignored): does each row of the file used have an identical row in the other file,
        # on the original strings and on the numeric values (spelling of numbers ignored)
        def numeric_form(d):
            return d.assign(**{c: pd.to_numeric(d[c]).astype(float).map(repr) for c in d.columns if is_numeric(d[c])})
        for name, (X, Y) in {"text": (A, B), "value": (numeric_form(A), numeric_form(B))}.items():
            ca = X.value_counts(); cb = Y.value_counts()
            common = int(pd.concat([ca, cb], axis=1).fillna(0).min(axis=1).sum())
            res[f"n_rows_matched_ignoring_order_{name}"] = common
        res["only_order_differs"] = (not res["same_order_and_content"]) and res["n_rows_matched_ignoring_order_text"] == len(A)
        res["all_cells_equal_as_text"] = all(r["n_cells_differing_as_text"] == 0 for r in rows)
        res["all_cells_equal_as_value"] = all(r.get("n_cells_differing_as_number", r["n_cells_differing_as_text"]) == 0 for r in rows)
    else:
        res["note"] = "Column names or number of rows differ: cells not compared."

    res["deduplication"] = {}
    for name, p in [("used", a.used), ("public", a.public)]:
        _, y, info = load_hr14999(p)
        res["deduplication"][name] = dict(info, positive_rate=round(float(y.mean()), 6))

    res.update(**git_state(), python=sys.version.split()[0], pandas=pd.__version__, platform=platform.platform(),
               started=datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S %z"))
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/hr14999_vs_giripujar.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1); fh.write("\n")
    pd.DataFrame(rows).to_csv(f"{OUT}/hr14999_vs_giripujar_by_column.csv", index=False, lineterminator="\n")

    print(json.dumps({k: v for k, v in res.items() if k != "git_status"}, ensure_ascii=False, indent=1))
    if rows:
        pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90)
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

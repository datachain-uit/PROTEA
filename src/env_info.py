"""env_info.py: record the run environment, the full Git state and a line-ending-independent hash.

    from env_info import environment_info, git_state, sha256_lf
    json.dump(dict(..., **git_state(), **environment_info(), code_sha256_lf=sha256_lf(__file__)), ...)

environment_info(): Python, platform, NumPy, scikit-learn, SciPy, pandas, XGBoost, LightGBM, CatBoost.
git_state(): git_head; git_dirty = True if a tracked file is modified OR an untracked .py/.yaml/.yml file exists,
  including in new folders and in names with spaces or non-ASCII characters; git_uncommitted = list of those files.
sha256_lf(path): SHA-256 after converting CRLF to LF (same content -> same hash on every operating system).
"""
import hashlib, importlib, platform, subprocess


def _ver(name):
    try:
        return importlib.import_module(name).__version__
    except Exception:
        return None


def environment_info():
    env = dict(python=platform.python_version(), platform=platform.platform(), machine=platform.machine())
    for name in ("numpy", "sklearn", "scipy", "pandas", "xgboost", "lightgbm", "catboost"):
        env[name] = _ver(name)
    return env


def git_state():
    """--untracked-files=all (new folders are not collapsed), core.quotePath=false (non-ASCII names are not
    octal-escaped), quotes around names with spaces are removed, output read as UTF-8."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
        out = subprocess.run(["git", "-c", "core.quotePath=false", "status", "--porcelain", "--untracked-files=all"],
                             capture_output=True, text=True, encoding="utf-8").stdout
    except Exception:
        return dict(git_head=None, git_dirty=None, git_uncommitted=None)
    lines = out.splitlines()
    name = lambda l: l[3:].strip().strip('"')  # noqa: E731
    modified = [l for l in lines if not l.startswith("??")]
    new = [l for l in lines if l.startswith("??") and name(l).endswith((".py", ".yaml", ".yml"))]
    return dict(git_head=head, git_dirty=bool(modified or new), git_uncommitted=[name(l) for l in modified + new])


def sha256_lf(path):
    return hashlib.sha256(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()

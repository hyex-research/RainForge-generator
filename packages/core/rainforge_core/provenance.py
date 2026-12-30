"""Provenance and reproducibility audit trail for RainForge runs.

Why this exists
---------------
A synthetic precipitation record is only usable in a scientific, operational or
policy setting if someone else can reconstruct how it was made.  This module
records, for one run, everything needed to do that: the identity and checksum
of the input data, the preprocessing applied, the *fully resolved* parameter
set (defaults included, not only the keys the user happened to write), every
random seed, the code version and the versions of the libraries it ran against,
an ordered log of the actions performed with their timings, and the checksum of
every artifact produced.

Two artifacts are written next to the run's outputs:

``provenance.json``
    The machine-readable record.  Stable schema, safe to diff between runs.
``PROVENANCE.md``
    The same record rendered for a human reader.

A recorded run can later be checked with :func:`verify`, which re-hashes the
inputs and outputs and compares the current code and library versions against
the ones the run used, reporting what has drifted.

Typical use::

    prov = ProvenanceRecorder(out_dir, tool="run_pipeline.py")
    prov.record_input(cfg_path, role="config")
    prov.record_input(input_nc, role="input-data", product="GPM IMERG Final V07")
    with prov.action("events", threshold=0.1):
        ...
    prov.record_resolved("events", event_cfg)      # dataclass or dict
    prov.record_seeds(base=0, members=[0, 100003])
    prov.record_output(out_dir / "generated_cube.nc", role="synthetic-cube")
    prov.finalize(status="ok")
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "rainforge-provenance"
SCHEMA_VERSION = "1.0"

#: Files larger than this are recorded by size only; hashing them would dominate
#: the run time and the size itself is already a strong change signal.
MAX_HASH_BYTES = 4 * 1024**3
#: Directories (zarr stores) larger than this get a manifest of names and sizes
#: instead of a content hash.
MAX_DIR_HASH_BYTES = 2 * 1024**3

_PACKAGES = [
    "numpy", "pandas", "xarray", "scipy", "scikit-learn", "zarr",
    "netCDF4", "dask", "matplotlib", "pyyaml", "pyarrow",
]


# ── helpers ──────────────────────────────────────────────────────────────

def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _dir_size(path: Path) -> tuple[int, int]:
    total = n = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
            n += 1
    return total, n


def sha256_dir(path: Path) -> str:
    """Content hash of a directory: sha256 over ``relpath\\0sha256`` lines, sorted.

    Order-independent and rename-sensitive, so two runs that wrote the same
    zarr store agree even if the filesystem enumerates it differently.
    """
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(path)).encode())
            h.update(b"\0")
            h.update(sha256_file(p).encode())
            h.update(b"\n")
    return h.hexdigest()


def describe_path(path: str | Path, *, hash_content: bool = True) -> dict[str, Any]:
    """Identity record for a file or directory: size, mtime and checksum."""
    p = Path(path)
    rec: dict[str, Any] = {"path": str(p.resolve()), "exists": p.exists()}
    if not p.exists():
        return rec
    if p.is_dir():
        size, n = _dir_size(p)
        rec.update(kind="directory", n_files=n, size_bytes=size,
                   mtime_utc=datetime.fromtimestamp(p.stat().st_mtime,
                                                    timezone.utc).isoformat(timespec="seconds"))
        if not hash_content:
            rec["sha256"] = None
            rec["hash_scope"] = "not-hashed-by-request"
        elif size <= MAX_DIR_HASH_BYTES:
            rec["sha256"] = sha256_dir(p)
            rec["hash_scope"] = "directory-manifest"
        else:
            rec["sha256"] = None
            rec["hash_scope"] = "skipped-too-large"
        return rec
    st = p.stat()
    rec.update(kind="file", size_bytes=st.st_size,
               mtime_utc=datetime.fromtimestamp(st.st_mtime,
                                                timezone.utc).isoformat(timespec="seconds"))
    if not hash_content:
        rec["sha256"] = None
        rec["hash_scope"] = "not-hashed-by-request"
    elif st.st_size <= MAX_HASH_BYTES:
        rec["sha256"] = sha256_file(p)
        rec["hash_scope"] = "file"
    else:
        rec["sha256"] = None
        rec["hash_scope"] = "skipped-too-large"
    return rec


def _git(root: Path, *args: str, strip: bool = True) -> str | None:
    """Run a git command; ``strip=False`` preserves the leading status columns
    that ``git status --porcelain`` puts in front of every path."""
    try:
        out = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                             text=True, timeout=15)
        if out.returncode != 0:
            return None
        return out.stdout.strip() if strip else out.stdout
    except Exception:
        return None


def git_info(root: Path | None = None) -> dict[str, Any]:
    root = Path(root or Path(__file__).resolve().parents[3])
    commit = _git(root, "rev-parse", "HEAD")
    if commit is None:
        return {"available": False, "root": str(root)}
    status = _git(root, "status", "--porcelain", strip=False)
    return {
        "available": True,
        "root": str(root),
        "commit": commit,
        "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "describe": _git(root, "describe", "--tags", "--always", "--dirty"),
        "remote": _git(root, "config", "--get", "remote.origin.url"),
        "dirty": bool((status or "").strip()),
        "uncommitted_files": [ln[3:] for ln in (status or "").splitlines() if ln][:50],
    }


def package_versions(names: list[str] | None = None) -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version
    out: dict[str, str | None] = {}
    for name in names or _PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
        except Exception:
            out[name] = None
    return out


def environment_info() -> dict[str, Any]:
    try:
        import rainforge_core
        rf_version = getattr(rainforge_core, "__version__", None)
        rf_path = str(Path(rainforge_core.__file__).resolve().parent)
    except Exception:
        rf_version, rf_path = None, None
    return {
        "hostname": socket.gethostname(),
        "user": getpass.getuser(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "cpu_count": os.cpu_count(),
        "rainforge_core": {"version": rf_version, "path": rf_path},
        "packages": package_versions(),
    }


def _jsonable(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item") and getattr(obj, "shape", None) == ():
        try:
            return obj.item()
        except Exception:
            pass
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


# ── recorder ─────────────────────────────────────────────────────────────

class ProvenanceRecorder:
    """Accumulates the audit trail of one run and writes it out."""

    def __init__(self, out_dir: str | Path, *, tool: str = "rainforge",
                 argv: list[str] | None = None, git_root: Path | None = None):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.started = time.time()
        self.record: dict[str, Any] = {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "run": {
                "id": hashlib.sha256(
                    f"{time.time_ns()}:{os.getpid()}:{socket.gethostname()}".encode()
                ).hexdigest()[:16],
                "tool": tool,
                "argv": argv if argv is not None else list(sys.argv),
                "working_directory": str(Path.cwd()),
                "output_directory": str(self.out_dir.resolve()),
                "started_utc": _utc(),
            },
            "environment": environment_info(),
            "code": git_info(git_root),
            "inputs": [],
            "preprocessing": [],
            "configuration": {"as_given": None, "resolved": {}},
            "seeds": {},
            "actions": [],
            "outputs": [],
            "measurements": {},
        }

    # -- inputs / preprocessing ------------------------------------------
    def record_input(self, path: str | Path, *, role: str = "input",
                     hash_content: bool = True, **identity: Any) -> None:
        rec = {"role": role, **describe_path(path, hash_content=hash_content)}
        if identity:
            rec["identity"] = _jsonable(identity)
        self.record["inputs"].append(rec)

    def record_preprocessing(self, step: str, **details: Any) -> None:
        self.record["preprocessing"].append({"step": step, **_jsonable(details)})

    # -- configuration ----------------------------------------------------
    def record_config_as_given(self, cfg: Any, path: str | Path | None = None) -> None:
        self.record["configuration"]["as_given"] = _jsonable(cfg)
        if path is not None:
            self.record["configuration"]["config_path"] = str(Path(path).resolve())

    def record_resolved(self, name: str, cfg: Any) -> None:
        """Record a *fully resolved* config object (dataclass or dict).

        This is the value that matters for reproduction: it carries the
        defaults the user did not write down.
        """
        self.record["configuration"]["resolved"][name] = _jsonable(cfg)

    def record_seeds(self, **seeds: Any) -> None:
        self.record["seeds"].update(_jsonable(seeds))

    def measure(self, name: str, value: Any) -> None:
        """Attach a measured quantity (e.g. realized transform statistics)."""
        self.record["measurements"][name] = _jsonable(value)

    # -- actions ----------------------------------------------------------
    @contextmanager
    def action(self, name: str, **details: Any):
        entry: dict[str, Any] = {
            "action": name, "started_utc": _utc(), **_jsonable(details),
        }
        t0 = time.time()
        try:
            yield entry
        except Exception as e:
            entry.update(status="failed", error=f"{type(e).__name__}: {e}",
                         duration_s=round(time.time() - t0, 3))
            self.record["actions"].append(entry)
            raise
        entry.update(status="ok", duration_s=round(time.time() - t0, 3))
        self.record["actions"].append(entry)

    # -- outputs ----------------------------------------------------------
    def record_output(self, path: str | Path, *, role: str = "output",
                      hash_content: bool = True, **details: Any) -> None:
        rec = {"role": role, **describe_path(path, hash_content=hash_content)}
        if details:
            rec.update(_jsonable(details))
        self.record["outputs"].append(rec)

    def record_outputs_under(self, root: str | Path, *, patterns: tuple[str, ...] = ("*",),
                             role: str = "output", skip: tuple[str, ...] = ()) -> None:
        """Record every top-level artifact under *root* (files and zarr stores)."""
        root = Path(root)
        seen: set[Path] = set()
        for pat in patterns:
            for p in sorted(root.glob(pat)):
                if p in seen or p.name in skip or p.name in {"provenance.json", "PROVENANCE.md"}:
                    continue
                seen.add(p)
                self.record_output(p, role=role)

    # -- finalize ---------------------------------------------------------
    def finalize(self, status: str = "ok", error: str | None = None) -> Path:
        self.record["run"].update(
            finished_utc=_utc(),
            duration_s=round(time.time() - self.started, 3),
            status=status,
        )
        if error:
            self.record["run"]["error"] = error
        json_path = self.out_dir / "provenance.json"
        json_path.write_text(json.dumps(self.record, indent=2, default=str) + "\n",
                             encoding="utf-8")
        (self.out_dir / "PROVENANCE.md").write_text(render_markdown(self.record),
                                                    encoding="utf-8")
        return json_path


# ── rendering ────────────────────────────────────────────────────────────

def _fmt_size(n: int | None) -> str:
    if n is None:
        return "-"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return str(n)


def _short(h: str | None) -> str:
    return f"`{h[:16]}…`" if h else "-"


def render_markdown(rec: dict[str, Any]) -> str:
    run, env, code = rec["run"], rec["environment"], rec["code"]
    L: list[str] = []
    A = L.append
    A(f"# Provenance record — {run['tool']}\n")
    A(f"Run `{run['id']}` · {run.get('status', '?')} · "
      f"{run['started_utc']} → {run.get('finished_utc', '?')} "
      f"({run.get('duration_s', '?')} s)\n")
    A(f"- **Command**: `{' '.join(run['argv'])}`")
    A(f"- **Working directory**: `{run['working_directory']}`")
    A(f"- **Output directory**: `{run['output_directory']}`")
    if run.get("error"):
        A(f"- **Error**: {run['error']}")
    A("")

    A("## Code version\n")
    if code.get("available"):
        A(f"- commit `{code['commit']}` on `{code.get('branch')}` "
          f"({'**dirty working tree**' if code.get('dirty') else 'clean'})")
        if code.get("describe"):
            A(f"- describe: `{code['describe']}`")
        if code.get("remote"):
            A(f"- remote: {code['remote']}")
        if code.get("uncommitted_files"):
            A(f"- uncommitted: {', '.join('`%s`' % f for f in code['uncommitted_files'][:10])}"
              + (" …" if len(code["uncommitted_files"]) > 10 else ""))
    else:
        A("- git metadata unavailable (not a repository or git not installed)")
    rf = env.get("rainforge_core", {})
    A(f"- rainforge_core {rf.get('version') or '(unversioned)'} at `{rf.get('path')}`")
    A("")

    A("## Environment\n")
    A(f"- {env['platform']} · {env['machine']} · {env['cpu_count']} CPUs · "
      f"host `{env['hostname']}` · user `{env['user']}`")
    A(f"- Python {env['python_version']} (`{env['python_executable']}`)"
      + (f", conda env `{env['conda_env']}`" if env.get("conda_env") else ""))
    pkgs = ", ".join(f"{k} {v}" for k, v in env["packages"].items() if v)
    A(f"- packages: {pkgs}")
    A("")

    if rec["inputs"]:
        A("## Inputs\n")
        A("| Role | Path | Size | SHA-256 |")
        A("|---|---|---|---|")
        for i in rec["inputs"]:
            A(f"| {i['role']} | `{i['path']}` | {_fmt_size(i.get('size_bytes'))} | "
              f"{_short(i.get('sha256'))} |")
        A("")
        for i in rec["inputs"]:
            if i.get("identity"):
                A(f"**{i['role']}** — " + " · ".join(
                    f"{k}: {v}" for k, v in i["identity"].items()))
        A("")

    if rec["preprocessing"]:
        A("## Preprocessing\n")
        for s in rec["preprocessing"]:
            det = " · ".join(f"{k}={v}" for k, v in s.items() if k != "step")
            A(f"- **{s['step']}**" + (f" — {det}" if det else ""))
        A("")

    A("## Configuration (fully resolved)\n")
    A("Every parameter actually in force, including defaults the config did not set.\n")
    for name, cfgv in rec["configuration"]["resolved"].items():
        A(f"### {name}\n")
        A("```json")
        A(json.dumps(cfgv, indent=2))
        A("```\n")
    if rec["configuration"].get("config_path"):
        A(f"Config file as given: `{rec['configuration']['config_path']}` "
          "(verbatim copy in the record's `configuration.as_given`).\n")

    if rec["seeds"]:
        A("## Random seeds\n")
        A("```json")
        A(json.dumps(rec["seeds"], indent=2))
        A("```\n")

    if rec["actions"]:
        A("## Actions performed\n")
        A("| # | Action | Status | Duration (s) | Details |")
        A("|---:|---|---|---:|---|")
        for n, a in enumerate(rec["actions"], 1):
            det = " · ".join(
                f"{k}={v}" for k, v in a.items()
                if k not in {"action", "status", "duration_s", "started_utc", "error"})
            A(f"| {n} | {a['action']} | {a['status']} | {a.get('duration_s', '')} | {det} |")
        A("")

    if rec["measurements"]:
        A("## Measurements\n")
        A("```json")
        A(json.dumps(rec["measurements"], indent=2))
        A("```\n")

    if rec["outputs"]:
        A("## Outputs\n")
        A("| Role | Path | Size | SHA-256 |")
        A("|---|---|---|---|")
        for o in rec["outputs"]:
            A(f"| {o['role']} | `{o['path']}` | {_fmt_size(o.get('size_bytes'))} | "
              f"{_short(o.get('sha256'))} |")
        A("")

    A("## How to reproduce\n")
    A("1. Check out the code at the commit above (a dirty tree means the record is "
      "not fully reconstructible from git alone).")
    A("2. Recreate the environment with the listed Python and package versions.")
    A("3. Confirm the inputs by SHA-256.")
    A("4. Re-run the command with the resolved configuration and the recorded seeds.")
    A("5. Compare with `python scripts/run_pipeline.py --verify <this provenance.json>`.\n")
    return "\n".join(L)


# ── verification ─────────────────────────────────────────────────────────

def verify(provenance_json: str | Path, *, check_outputs: bool = True) -> dict[str, Any]:
    """Re-check a recorded run against the current filesystem and environment.

    Returns a report with one row per checked item and an overall ``ok`` flag.
    """
    rec = json.loads(Path(provenance_json).read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []

    def check_paths(items: list[dict], kind: str) -> None:
        for it in items:
            p = Path(it["path"])
            row = {"kind": kind, "role": it.get("role"), "path": it["path"]}
            if not p.exists():
                row.update(status="MISSING", detail="path no longer exists")
            elif it.get("sha256") is None:
                row.update(status="SKIPPED", detail=f"not hashed ({it.get('hash_scope')})")
            else:
                now = sha256_dir(p) if p.is_dir() else sha256_file(p)
                row.update(status="MATCH" if now == it["sha256"] else "DIFFERS",
                           detail=None if now == it["sha256"]
                           else f"recorded {it['sha256'][:12]}… now {now[:12]}…")
            checks.append(row)

    check_paths(rec.get("inputs", []), "input")
    if check_outputs:
        check_paths(rec.get("outputs", []), "output")

    old_code = rec.get("code", {})
    new_code = git_info(Path(old_code["root"]) if old_code.get("root") else None)
    if old_code.get("available") and new_code.get("available"):
        same = old_code.get("commit") == new_code.get("commit")
        checks.append({
            "kind": "code", "role": "git-commit", "path": new_code.get("root"),
            "status": "MATCH" if same else "DIFFERS",
            "detail": None if same else
                      f"recorded {old_code['commit'][:12]}… now {new_code['commit'][:12]}…",
        })
        if old_code.get("dirty") or new_code.get("dirty"):
            checks.append({"kind": "code", "role": "working-tree", "path": new_code.get("root"),
                           "status": "WARN",
                           "detail": "working tree was/is dirty; the commit alone does not "
                                     "pin the code that ran"})

    old_pkgs = rec.get("environment", {}).get("packages", {})
    new_pkgs = package_versions(list(old_pkgs))
    for name, old_v in old_pkgs.items():
        new_v = new_pkgs.get(name)
        if old_v is None and new_v is None:
            continue
        same = old_v == new_v
        checks.append({"kind": "environment", "role": f"package:{name}", "path": None,
                       "status": "MATCH" if same else "DIFFERS",
                       "detail": None if same else f"recorded {old_v} now {new_v}"})

    old_py = rec.get("environment", {}).get("python_version")
    same = old_py == platform.python_version()
    checks.append({"kind": "environment", "role": "python", "path": None,
                   "status": "MATCH" if same else "DIFFERS",
                   "detail": None if same else
                             f"recorded {old_py} now {platform.python_version()}"})

    n_bad = sum(c["status"] in {"MISSING", "DIFFERS"} for c in checks)
    return {
        "provenance": str(Path(provenance_json).resolve()),
        "run_id": rec.get("run", {}).get("id"),
        "checked": len(checks),
        "n_differences": n_bad,
        "ok": n_bad == 0,
        "checks": checks,
    }


def format_verify_report(report: dict[str, Any]) -> str:
    L = [f"Provenance verification — {report['provenance']}",
         f"run {report['run_id']}: {report['checked']} checks, "
         f"{report['n_differences']} difference(s)", ""]
    width = max((len(c["role"] or "") for c in report["checks"]), default=10)
    for c in report["checks"]:
        line = f"  {c['status']:<8} {c['kind']:<12} {(c['role'] or ''):<{width}}"
        if c.get("detail"):
            line += f"  {c['detail']}"
        L.append(line)
    L.append("")
    L.append("RESULT: reproducible as recorded" if report["ok"]
             else "RESULT: the run is NOT reproducible as recorded (see DIFFERS/MISSING above)")
    return "\n".join(L)

#!/usr/bin/env python
"""X7 scheduler: runs the x7_matrix.py jobs with fixed resource controls and per-run records.

Resource controls (round-5 decisions):
  * one physical core per process (taskset; cores 0-23 only, never the SMT siblings 24-47),
    spread over the four CCDs; OMP / MKL / OpenBLAS / NUMBA threads = 1;
  * concurrency read from runs_x7/_control.json at every step (start 8; raise by editing it);
  * at most two 9-degree jobs at once, and a memory gate: the estimated peak of the running jobs
    plus the new one stays within mem_budget_gb, and MemAvailable keeps mem_reserve_gb free;
  * the longest domain runs start first, the four-fold CV last; ARF jobs wait for their domain run.

Each job directory holds launch.sh, run.log, time.txt (/usr/bin/time -v), rc and status.json
(state, exit code, wall / CPU time, peak RSS, core, commit, integrity checks). A job that failed
or was interrupted is rerun alone with --retry ID (its old directory is kept as <id>.attempt<n>).
The scheduler refuses to start, and stops launching, if tracked code differs from the recorded
commit. It is safe to restart: running jobs are re-attached through their pid and rc file.

  setsid nohup python audit/revision/scripts/x7_run.py > audit/revision/runs_x7/scheduler.log 2>&1 &
  python audit/revision/scripts/x7_run.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x7_matrix as X  # noqa: E402

ROOT, RUNS = X.ROOT, X.RUNS
CONTROL = RUNS / "_control.json"
DEFAULT_CONTROL = {"parallel": 8, "max_nine_deg": 2, "mem_budget_gb": 280, "mem_reserve_gb": 60,
                   "pause": False}
PHYS = list(range(24))                       # physical cores; 24-47 are their SMT siblings
CCD = {c: c // 6 for c in PHYS}
CODE_PATHS = ["packages", "scripts", "audit/revision/scripts"]
MEMBER_FILES = ("tokens.parquet", "events.parquet", "hourly.npz", "annual_maxima.npz",
                "cell_dry_spells.npz", "member_stats.json")
POLL_S = 20


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def code_state() -> tuple[str, list[str]]:
    """HEAD and the tracked code files that differ from it (plus untracked files in packages/)."""
    head = git("rev-parse", "HEAD").strip()
    dirty = [ln for ln in git("status", "--porcelain", "--untracked-files=no", "--",
                              *CODE_PATHS).splitlines() if ln.strip()]
    dirty += ["?? " + f for f in git("ls-files", "--others", "--exclude-standard",
                                     "packages").splitlines() if f.endswith(".py")]
    return head, dirty


def read_control() -> dict:
    c = dict(DEFAULT_CONTROL)
    try:
        c.update(json.loads(CONTROL.read_text()))
    except (OSError, ValueError):
        pass
    c["parallel"] = max(0, min(int(c["parallel"]), len(PHYS)))
    return c


def mem_available_gb() -> float:
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) / 1024 ** 2
    return 0.0


def tree_rss_gb(pid: int) -> float:
    """Resident memory of a process and all its descendants (GB)."""
    total, todo = 0, [pid]
    while todo:
        q = todo.pop()
        try:
            for ln in Path(f"/proc/{q}/status").read_text().splitlines():
                if ln.startswith("VmRSS:"):
                    total += int(ln.split()[1])
            todo += [int(c) for c in Path(f"/proc/{q}/task/{q}/children").read_text().split()]
        except (OSError, ValueError):
            pass
    return total / 1024 ** 2


def pid_alive(pid: int, marker: str) -> bool:
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
    except OSError:
        return False
    return marker in cmd


def parse_time(p: Path) -> dict:
    """/usr/bin/time -v output -> wall, user, sys seconds and peak RSS in GB."""
    out = {}
    if not p.exists():
        return out
    for ln in p.read_text(errors="replace").splitlines():
        ln = ln.strip()
        if ln.startswith("User time (seconds):"):
            out["user_s"] = float(ln.split(":")[-1])
        elif ln.startswith("System time (seconds):"):
            out["sys_s"] = float(ln.split(":")[-1])
        elif ln.startswith("Maximum resident set size (kbytes):"):
            out["max_rss_gb"] = round(int(ln.split(":")[-1]) / 1024 ** 2, 2)
        elif ln.startswith("Elapsed (wall clock) time"):
            t = ln.split("):")[-1].strip().split(":")
            s = 0.0
            for part in t:
                s = s * 60 + float(part)
            out["wall_s"] = s
        elif ln.startswith("Command terminated by signal"):
            out["signal"] = ln
    if "user_s" in out:
        out["cpu_s"] = round(out["user_s"] + out.get("sys_s", 0.0), 1)
    return out


def integrity(job: dict) -> dict:
    """Output checks of a finished job: the metrics file parses and holds 100 members of the
    expected scoring scope; the member store is complete; the provenance record exists."""
    d = Path(job["dir"])
    chk: dict = {}
    if job["kind"] == "arf":
        f = Path(job["metrics_file"])
        try:
            m = json.loads(f.read_text())
            chk["metrics_parse"] = True
            chk["members_100"] = m.get("members") == X.MEMBERS
            chk["members_identical_to_run"] = m.get("members_checked_against") is not None
        except (OSError, ValueError):
            chk["metrics_parse"] = False
        chk["ok"] = all(v for k, v in chk.items())
        return chk
    try:
        m = json.loads((d / "ensemble_metrics.json").read_text())
        chk["metrics_parse"] = True
    except (OSError, ValueError):
        chk["metrics_parse"] = False
        chk["ok"] = False
        return chk
    chk["members_100"] = m.get("n_members") == X.MEMBERS
    core = "scores_scope" in m
    chk["scope_" + job["scope"]] = (core and not m.get("spatial")) if job["scope"] == "core" \
        else (not core and bool(m.get("spatial")))
    mem = d / "members"
    chk["member_files"] = all((mem / f).exists() for f in MEMBER_FILES)
    try:
        import numpy as np
        z = np.load(mem / "hourly.npz")
        chk["member_ids_0_99"] = z["members"].tolist() == list(range(X.MEMBERS))
    except Exception:  # noqa: BLE001
        chk["member_ids_0_99"] = False
    chk["provenance"] = (d / "run_provenance.json").exists()
    if "--obs" in job["cmd"]:
        chk["independent_reference"] = bool(m.get("independent_reference")) or \
            "obs_years" in json.dumps(m.get("provenance", {}))
    chk["ok"] = all(v for k, v in chk.items())
    return chk


class Scheduler:
    def __init__(self, jobs: list[dict], commit: str, dry: bool = False):
        self.jobs = {j["id"]: j for j in jobs}
        self.commit = commit
        self.dry = dry
        self.status: dict[str, dict] = {}
        for jid, j in self.jobs.items():
            sp = Path(j["dir"]) / "status.json"
            st = json.loads(sp.read_text()) if sp.exists() else {"state": "queued", "attempts": 0}
            self.status[jid] = st

    # ── bookkeeping ────────────────────────────────────────────────────────
    def save(self, jid: str) -> None:
        d = Path(self.jobs[jid]["dir"])
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "status.json.tmp"
        tmp.write_text(json.dumps(self.status[jid], indent=1) + "\n")
        tmp.replace(d / "status.json")

    def running(self) -> list[str]:
        return [k for k, s in self.status.items() if s["state"] == "running"]

    def write_table(self) -> None:
        cols = ["id", "group", "region", "scope", "state", "exit_code", "attempts", "core",
                "start_utc", "end_utc", "wall_h", "cpu_h", "max_rss_gb", "est_h_low_load",
                "est_gb", "integrity_ok", "commit"]
        rows = []
        for jid, j in self.jobs.items():
            s = self.status[jid]
            rows.append({"id": jid, "group": j["group"], "region": j["region"], "scope": j["scope"],
                         "state": s["state"], "exit_code": s.get("exit_code"),
                         "attempts": s.get("attempts", 0), "core": s.get("core"),
                         "start_utc": s.get("start_utc"), "end_utc": s.get("end_utc"),
                         "wall_h": round(s["wall_s"] / 3600, 3) if s.get("wall_s") else None,
                         "cpu_h": round(s["cpu_s"] / 3600, 3) if s.get("cpu_s") else None,
                         "max_rss_gb": s.get("max_rss_gb"), "est_h_low_load": j["est_h"],
                         "est_gb": j["est_gb"],
                         "integrity_ok": (s.get("integrity") or {}).get("ok"),
                         "commit": s.get("commit")})
        tmp = RUNS / "status.csv.tmp"
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        tmp.replace(RUNS / "status.csv")
        # remaining budget: per class, measured wall / low-load estimate of the finished jobs
        done = [r for r in rows if r["state"] == "done" and r["wall_h"]]
        ratio_all = (sum(r["wall_h"] for r in done) / sum(r["est_h_low_load"] for r in done)
                     if done else None)
        by_cls: dict[str, list] = {}
        for r in done:
            by_cls.setdefault(self.jobs[r["id"]]["class"], []).append(r)
        ratio = {c: sum(r["wall_h"] for r in v) / sum(r["est_h_low_load"] for r in v)
                 for c, v in by_cls.items()}
        left = [r for r in rows if r["state"] in ("queued", "running")]
        proj = None
        if ratio_all:
            proj = sum(r["est_h_low_load"] * ratio.get(self.jobs[r["id"]]["class"], ratio_all)
                       for r in left)
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["state"]] = counts.get(r["state"], 0) + 1
        prog = {"updated_utc": now(), "commit": self.commit, "counts": counts,
                "core_h_used": round(sum((r["cpu_h"] or 0) for r in rows), 2),
                "wall_h_sum_done": round(sum(r["wall_h"] for r in done), 2),
                "load_factor_by_class": {c: round(v, 2) for c, v in ratio.items()},
                "load_factor_all": round(ratio_all, 2) if ratio_all else None,
                "remaining_core_h_projected": round(proj, 1) if proj is not None else None,
                "control": read_control(), "mem_available_gb": round(mem_available_gb(), 1),
                "loadavg": os.getloadavg()}
        (RUNS / "progress.json").write_text(json.dumps(prog, indent=1) + "\n")

    # ── job life cycle ─────────────────────────────────────────────────────
    def poll(self) -> None:
        for jid in self.running():
            s, d = self.status[jid], Path(self.jobs[jid]["dir"])
            rc = d / "rc"
            if rc.exists():
                code = int(rc.read_text().strip() or -1)
                s.update(parse_time(d / "time.txt"))
                s["exit_code"] = code
                s["end_utc"] = now()
                if code == 0:
                    s["integrity"] = integrity(self.jobs[jid])
                    s["state"] = "done" if s["integrity"]["ok"] else "invalid"
                else:
                    s["state"] = "failed"
                log(f"{jid}: {s['state']} (exit {code}, wall {s.get('wall_s', 0) / 3600:.2f} h, "
                    f"RSS {s.get('max_rss_gb')} GB)")
                self.save(jid)
            elif not pid_alive(s.get("pid", -1), str(d / "launch.sh")):
                s["state"] = "interrupted"
                s["end_utc"] = now()
                log(f"{jid}: interrupted (no exit code and the process is gone)")
                self.save(jid)

    def eligible(self, ctl: dict) -> str | None:
        run = self.running()
        nine = sum(self.jobs[k]["nine_deg"] for k in run)
        mem_est = sum(self.jobs[k]["est_gb"] for k in run)
        # memory the running jobs are still expected to take, beyond what they hold now
        pending = sum(max(0.0, self.jobs[k]["est_gb"] - tree_rss_gb(self.status[k].get("pid", -1)))
                      for k in run)
        avail = mem_available_gb() - pending
        queued = [k for k, s in self.status.items() if s["state"] == "queued"]
        queued.sort(key=lambda k: (self.jobs[k]["priority"], -self.jobs[k]["est_h"], k))
        for k in queued:
            j = self.jobs[k]
            if any(self.status[a]["state"] != "done" for a in j["after"] if a in self.status):
                continue
            if j["nine_deg"] and nine >= ctl["max_nine_deg"]:
                continue
            if mem_est + j["est_gb"] > ctl["mem_budget_gb"]:
                continue
            if avail - j["est_gb"] < ctl["mem_reserve_gb"]:
                continue
            return k
        return None

    def pick_core(self) -> int | None:
        used = {self.status[k].get("core") for k in self.running()}
        free = [c for c in PHYS if c not in used]
        if not free:
            return None
        per_ccd = {i: sum(1 for c in used if c is not None and CCD[c] == i) for i in range(4)}
        return min(free, key=lambda c: (per_ccd[CCD[c]], c % 6 == 0, c))

    def launch(self, jid: str, core: int) -> None:
        j, s = self.jobs[jid], self.status[jid]
        d = Path(j["dir"])
        d.mkdir(parents=True, exist_ok=True)
        for f in ("rc", "rc.tmp", "time.txt"):
            (d / f).unlink(missing_ok=True)
        cmd = " ".join(shlex.quote(c) for c in j["cmd"])
        script = f"""#!/bin/bash
# X7 job {jid} (commit {self.commit}); written by audit/revision/scripts/x7_run.py
cd {shlex.quote(str(ROOT))}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
D={shlex.quote(str(d))}
taskset -c {core} /usr/bin/time -v -o "$D/time.txt" {cmd} > "$D/run.log" 2>&1
echo $? > "$D/rc.tmp" && mv "$D/rc.tmp" "$D/rc"
"""
        (d / "launch.sh").write_text(script)
        p = subprocess.Popen(["bash", str(d / "launch.sh")], cwd=ROOT, start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        s.update({"state": "running", "pid": p.pid, "core": core, "start_utc": now(),
                  "commit": self.commit, "cmd": j["cmd"], "attempts": s.get("attempts", 0) + 1,
                  "end_utc": None, "exit_code": None, "integrity": None})
        for k in ("wall_s", "user_s", "sys_s", "cpu_s", "max_rss_gb", "signal"):
            s.pop(k, None)
        self.save(jid)
        log(f"{jid}: started on core {core} (est {j['est_h']:.2f} h low load, {j['est_gb']} GB)")

    def requeue(self, jid: str) -> None:
        """Keep a failed / interrupted attempt as <dir>.attempt<n> and queue the job again."""
        s, d = self.status[jid], Path(self.jobs[jid]["dir"])
        n = s.get("attempts", 0)
        if d.exists():
            d.rename(d.with_name(f"{d.name}.attempt{n}"))
        self.status[jid] = {"state": "queued", "attempts": n}
        self.save(jid)
        log(f"{jid}: requeued (attempt {n} kept)")

    def block_orphans(self) -> None:
        """A queued job whose prerequisite ended without success cannot run: mark it blocked."""
        for k, s in self.status.items():
            if s["state"] == "queued" and any(
                    self.status[a]["state"] in ("failed", "invalid", "interrupted", "blocked")
                    for a in self.jobs[k]["after"] if a in self.status):
                s["state"] = "blocked"
                self.save(k)
                log(f"{k}: blocked (a prerequisite did not finish)")

    def step(self, head_ok: bool) -> None:
        self.poll()
        self.block_orphans()
        ctl = read_control()
        if not ctl["pause"] and head_ok:
            while len(self.running()) < ctl["parallel"]:
                jid = self.eligible(ctl)
                core = self.pick_core() if jid else None
                if jid is None or core is None:
                    break
                self.launch(jid, core)
        self.write_table()

    def finished(self) -> bool:
        return all(s["state"] not in ("queued", "running") for s in self.status.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the start order and exit")
    ap.add_argument("--only", default=None, help="comma-separated job ids (default: all)")
    ap.add_argument("--retry", default=None,
                    help="comma-separated job ids to requeue (failed, invalid or interrupted)")
    ap.add_argument("--retry-interrupted", action="store_true",
                    help="requeue every interrupted job at start")
    a = ap.parse_args()

    jobs = X.build()
    if a.only:
        keep = set(a.only.split(","))
        jobs = [j for j in jobs if j["id"] in keep]
    head, dirty = code_state()
    if a.dry_run:
        sch = Scheduler(jobs, head, dry=True)
        order = sorted(jobs, key=lambda j: (j["priority"], -j["est_h"], j["id"]))
        for j in order:
            print(f"{j['priority']} {j['id']:<28} {j['scope']:<4} est {j['est_h']:.2f} h "
                  f"{j['est_gb']:>3} GB  after={','.join(j['after']) or '-'}  "
                  f"state={sch.status[j['id']]['state']}")
        print(f"commit {head}; dirty code files: {len(dirty)}")
        return
    if dirty:
        sys.exit("refusing to start: tracked code differs from HEAD:\n  " + "\n  ".join(dirty))
    RUNS.mkdir(parents=True, exist_ok=True)
    cf = RUNS / "_commit.txt"
    if cf.exists() and cf.read_text().split()[0] != head:
        sys.exit(f"refusing to start: X7 was started at {cf.read_text().split()[0]}, HEAD is {head}")
    if not cf.exists():
        cf.write_text(f"{head}  {git('log', '-1', '--format=%s', head).strip()}  started {now()}\n")
    if not CONTROL.exists():
        CONTROL.write_text(json.dumps(DEFAULT_CONTROL, indent=1) + "\n")
    (RUNS / "_all_done").unlink(missing_ok=True)

    sch = Scheduler(jobs, head)
    sch.poll()                                  # re-attach or close jobs from an earlier session
    for jid, s in sch.status.items():           # re-evaluated after any retry below
        if s["state"] == "blocked":
            s["state"] = "queued"
            sch.save(jid)
    retry = set(a.retry.split(",")) if a.retry else set()
    for jid, s in sch.status.items():
        if jid in retry and s["state"] in ("failed", "invalid", "interrupted"):
            sch.requeue(jid)
        elif a.retry_interrupted and s["state"] == "interrupted":
            sch.requeue(jid)
    log(f"X7 scheduler: {len(jobs)} jobs at commit {head[:10]}; "
        f"{sum(s['state'] == 'done' for s in sch.status.values())} already done")
    last_mon = 0.0
    while True:
        h, dirty = code_state()
        ok = h == head and not dirty
        if not ok:
            log(f"code changed (HEAD {h[:10]}, {len(dirty)} dirty files): not launching")
        sch.step(ok)
        if time.time() - last_mon > 300:
            last_mon = time.time()
            with (RUNS / "monitor.csv").open("a") as f:
                la = os.getloadavg()
                f.write(f"{now()},{len(sch.running())},{read_control()['parallel']},"
                        f"{la[0]:.1f},{mem_available_gb():.1f}\n")
        if sch.finished():
            break
        time.sleep(POLL_S)
    bad = [k for k, s in sch.status.items() if s["state"] != "done"]
    (RUNS / "_all_done").write_text(f"{now()}  done {len(jobs) - len(bad)}/{len(jobs)}  "
                                    f"not done: {' '.join(bad) or '-'}\n")
    log(f"X7 finished: {len(jobs) - len(bad)}/{len(jobs)} done; not done: {bad or '-'}")


if __name__ == "__main__":
    main()

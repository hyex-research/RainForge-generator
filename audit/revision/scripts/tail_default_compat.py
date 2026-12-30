"""Compatibility of the native upper-tail default with older configurations.

Checks, after `duration_mode` / `--tail-duration` became `native` by default:
  1. TailConfig: default and an explicit older value.
  2. CLI (ensemble_eval.add_instantiation_args, shared by the scripts): the
     default and the explicit choices.
  3. Pipeline configs (scripts/run_pipeline.py): the fallback used when a
     `tail_rule` block omits `duration_mode`, and whether any tracked config
     enables the tail rule.
  4. Archived tail-rule runs: the time mapping each one recorded, so that a
     rerun can pass it explicitly (X7: run_provenance.json `arguments` and
     ensemble_metrics `instantiator.tail_rule.duration_mode`; v5 runs under
     projects/<p>/evaluation: only the latter).
  5. Launchers that switch the tail rule on without `--tail-duration`.

Output: audit/revision/results_x7/tail_default_compat.json
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from rainforge_core.retrieval import TailConfig  # noqa: E402
import ensemble_eval as E  # noqa: E402


def main() -> None:
    out: dict = {}
    # 1
    out["tailconfig_default"] = TailConfig().duration_mode
    out["tailconfig_explicit_token_daily"] = TailConfig(duration_mode="token_daily").duration_mode
    # 2
    ap = argparse.ArgumentParser(); E.add_instantiation_args(ap)
    out["cli_default"] = ap.parse_args([]).tail_duration
    out["cli_explicit"] = {v: ap.parse_args(["--tail-duration", v]).tail_duration for v in ("native", "token", "token_daily")}
    # 3
    src = (ROOT / "scripts/run_pipeline.py").read_text()
    out["pipeline_fallback"] = re.search(r'duration_mode=tr\.get\("duration_mode", "(\w+)"\)', src).group(1)
    tracked = subprocess.run(["git", "ls-files", "*.yaml", "*.yml", "*.json"], cwd=ROOT, capture_output=True,
                             text=True).stdout.split()
    import yaml

    def blocks(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "tail_rule" and isinstance(v, dict):
                    yield v
                yield from blocks(v)
        elif isinstance(o, list):
            for v in o:
                yield from blocks(v)

    cfg_hits = []
    for f in tracked:
        p = ROOT / f
        if p.stat().st_size > 2_000_000:
            continue
        try:
            doc = yaml.safe_load(p.read_text()) if f.endswith((".yaml", ".yml")) else json.loads(p.read_text())
        except Exception:
            continue
        for b in blocks(doc):
            if b.get("enabled"):
                cfg_hits.append({"file": f, "duration_mode": b.get("duration_mode", "<omitted: now native>")})
    out["tracked_configs_enabling_tail_rule"] = cfg_hits
    # 4
    x7 = collections.Counter(); x7_mismatch = []
    for prov in sorted((ROOT / "audit/revision/runs_x7").glob("*/run_provenance.json")):
        a = json.loads(prov.read_text()).get("arguments", {})
        if not a.get("tail_rule"):
            continue
        m = json.loads((prov.parent / "ensemble_metrics.json").read_text()) if (prov.parent / "ensemble_metrics.json").exists() else {}
        rec = ((m.get("instantiator") or {}).get("tail_rule") or {}).get("duration_mode")
        x7[a.get("tail_duration")] += 1
        if rec is not None and rec != a.get("tail_duration"):
            x7_mismatch.append(prov.parent.name)
    out["x7_tail_runs_by_recorded_argument"] = dict(x7)
    out["x7_argument_vs_instantiator_mismatch"] = x7_mismatch
    v5 = collections.Counter(); v5_noargs = 0
    for met in sorted(ROOT.glob("projects/*/evaluation/tail*_n100/ensemble_metrics.json")):
        d = json.loads(met.read_text())
        tr = (d.get("instantiator") or {}).get("tail_rule")
        if not tr:
            continue
        v5[tr.get("duration_mode")] += 1
        if "tail_duration" not in ((d.get("provenance") or {}).get("arguments") or {}):
            v5_noargs += 1
    out["v5_tail_runs_by_recorded_mode"] = dict(v5)
    out["v5_tail_runs_without_cli_record"] = v5_noargs
    # 5
    launchers = []
    for f in subprocess.run(["git", "ls-files", "scripts/*.py", "scripts/*.sh", "audit/revision/scripts/*.py",
                             "audit/revision/scripts/*.sh"], cwd=ROOT, capture_output=True, text=True).stdout.split():
        t = (ROOT / f).read_text(errors="ignore")
        if "--tail-rule" in t and "tail-duration" not in t:
            launchers.append(f)
    # run_tail_sensitivity.sh passes --tail-duration only in its hourly variant; its base command relies on the default
    launchers.append("scripts/run_tail_sensitivity.sh (base command; only the hourly variant sets --tail-duration)")
    out["launchers_with_tail_rule_but_no_tail_duration"] = launchers
    dest = ROOT / "audit/revision/results_x7/tail_default_compat.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

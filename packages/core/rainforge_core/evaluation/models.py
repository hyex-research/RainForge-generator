"""Data structures for evaluation results."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvaluationReport:
    """Container for all evaluation metrics and chart-ready JSON."""

    metrics: dict
    """Raw metric values (nested dict)."""

    charts: dict[str, dict]
    """Chart-ready JSON payloads keyed by chart name."""

    def save(self, out_dir: str) -> list[str]:
        """Save metrics.json and individual chart_*.json files.

        Returns list of written file paths.
        """
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        written = []

        mp = p / "metrics.json"
        mp.write_text(json.dumps(self.metrics, indent=2, default=str) + "\n")
        written.append(str(mp))

        for name, data in self.charts.items():
            cp = p / f"chart_{name}.json"
            cp.write_text(json.dumps(data, indent=2, default=str) + "\n")
            written.append(str(cp))

        return written

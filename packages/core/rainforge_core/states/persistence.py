"""Save event type definitions and cluster summaries to JSON."""

from __future__ import annotations

import json
from pathlib import Path


def save_event_type_definition(definition: dict, out_path: str) -> None:
    """Write an event type definition or cluster summary to JSON.

    Creates parent directories if they do not exist.
    """
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(definition, indent=2, ensure_ascii=False) + "\n")

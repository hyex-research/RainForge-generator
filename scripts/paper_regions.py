"""Single source of truth for the projects behind the paper's three regions.

Every script that produces a number or a figure for the manuscript must take
its project from here, never from a literal. Earlier, one experiment script
read ``projects/<region>_gap12`` while the adopted Saudi and Europe projects
were the ``_v3`` ones, so a figure panel and a supplement section were computed
on a different event library than the rest of the paper. ``require_adopted``
exists so a script can refuse to write a paper artefact from any other project.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ADOPTED: dict[str, str] = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
"""region -> adopted project (phi = 0.10 / 0.02 / 0.02; Sect. 2.1.6 of the paper)."""

ENSEMBLE: str = "ensemble_n100"
"""Evaluation directory (under <project>/evaluation/) of the 100-member ensemble
the paper reports."""

DISPLAY: dict[str, str] = {"amazon": "Amazon", "saudi": "Saudi Arabia", "europe": "Europe"}
PHI: dict[str, float] = {"amazon": 0.10, "saudi": 0.02, "europe": 0.02}
REGIONS: tuple[str, ...] = tuple(ADOPTED)


def project_dir(region: str) -> Path:
    """Absolute path of the adopted project of *region*."""
    if region not in ADOPTED:
        raise KeyError(f"unknown paper region {region!r}; expected one of {list(ADOPTED)}")
    return (ROOT / "projects" / ADOPTED[region]).resolve()


def require_adopted(project: Path | str, region: str) -> Path:
    """Return *project* if it is the adopted one for *region*, else raise.

    Use it in any script that writes a paper figure or a quoted number.
    """
    p = Path(project).resolve()
    want = project_dir(region)
    if p != want:
        raise SystemExit(
            f"[paper_regions] refusing to use {p} for region {region!r}: the paper's adopted "
            f"project is {want}. Pass the adopted project or write to a non-paper output.")
    return p

"""IMERG Final V07 half-hourly batch downloader for the RainForge precipitation
generator experiments.

Public surface:

    from imerg_download import (
        REGIONS, iter_month_files, build_url,
        make_session, download_month, write_manifest, read_manifest,
    )

See ``src/imerg_download/README.md`` for setup and usage.
"""

from .config import (
    REGIONS,
    Region,
    PRODUCT,
    bbox_to_gesdisc,
    SLOTS_PER_DAY,
)
from .gesdisc import build_url, iter_month_files, parse_template, MonthFile
from .auth import make_session, EarthdataAuthError
from .downloader import download_file, download_month, DownloadError
from .manifest import write_manifest, read_manifest, manifest_path

__all__ = [
    "REGIONS",
    "Region",
    "PRODUCT",
    "bbox_to_gesdisc",
    "SLOTS_PER_DAY",
    "build_url",
    "iter_month_files",
    "parse_template",
    "MonthFile",
    "make_session",
    "EarthdataAuthError",
    "download_file",
    "download_month",
    "DownloadError",
    "write_manifest",
    "read_manifest",
    "manifest_path",
]

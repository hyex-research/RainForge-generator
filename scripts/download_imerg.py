#!/usr/bin/env python
"""Batch-download GPM IMERG Final HH V07 precipitation subsets from NASA GES DISC.

Product : GPM_3IMERGHH_07  (GPM IMERG Final Precipitation L3 Half Hourly 0.1deg V07)
Variable: Grid/precipitation  (units: mm/hr -- see README for accumulation note)
Regions : amazon, saudi, europe  (3x3 deg boxes, see src/imerg_download/config.py)

------------------------------------------------------------------------------
SETUP (one time)
------------------------------------------------------------------------------
1. Register at https://urs.earthdata.nasa.gov and, under Profile -> Applications,
   authorize "NASA GESDISC DATA ARCHIVE".
2. Create ~/.netrc (NO credentials in this repo):

       machine urs.earthdata.nasa.gov
           login YOUR_USERNAME
           password YOUR_PASSWORD

   then:  chmod 600 ~/.netrc
   A cookie jar is written to ~/.urs_cookies automatically.

------------------------------------------------------------------------------
USAGE
------------------------------------------------------------------------------
Smoke test (one region, one month):
    python scripts/download_imerg.py --regions amazon \
        --start-year 2001 --end-year 2001 --months 1

Verify URL generation matches your web export, without downloading:
    python scripts/download_imerg.py --regions amazon \
        --start-year 2001 --end-year 2001 --months 1 --dry-run \
        --template data/subset_GPM_3IMERGHH_07_20260611_235712_.txt

Full production run (all three regions, 2001-2024):
    python scripts/download_imerg.py --regions amazon saudi europe \
        --start-year 2001 --end-year 2024 --max-workers 4

Reruns skip any granule already present with size > 0 (safe to resume).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Make src/ importable when run as a plain script.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from imerg_download import REGIONS, PRODUCT as _PRODUCT, make_session, download_month  # noqa: E402
from imerg_download.auth import EarthdataAuthError  # noqa: E402
from imerg_download.gesdisc import parse_template  # noqa: E402


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batch download IMERG Final HH V07 subsets from GES DISC.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--regions", nargs="+", default=list(REGIONS),
                   choices=list(REGIONS),
                   help="Regions to download (default: all).")
    p.add_argument("--start-year", type=int, required=True)
    p.add_argument("--end-year", type=int, required=True)
    p.add_argument("--months", nargs="+", type=int, default=list(range(1, 13)),
                   help="Months 1-12 (default: all).")
    p.add_argument("--root", default="data/imerg_raw",
                   help="Output root (default: data/imerg_raw).")
    p.add_argument("--source", choices=["otf", "opendap"], default="otf",
                   help="Download backend: 'otf' = GES DISC HTTP_services subsetter "
                        "(default); 'opendap' = Hyrax DAP4 constrained subset. Both "
                        "produce interchangeable .SUB.nc4 files in the same tree.")
    p.add_argument("--max-workers", type=int, default=2,
                   help="Concurrent downloads per month (default: 2). GES DISC "
                        "throttles per-IP (503/429) under load -- raising this "
                        "much above 2-4 tends to trip the limiter, not go faster.")
    p.add_argument("--retries", type=int, default=8)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--netrc", default=None, help="Path to .netrc (default: ~/.netrc).")
    p.add_argument("--cookies", default=None,
                   help="Path to cookie jar (default: ~/.urs_cookies).")
    p.add_argument("--version-letter", default=None,
                   help="Override IMERG V07 letter (default: B).")
    p.add_argument("--template", default=None,
                   help="GES DISC web-export links file; if given, its constant "
                        "parameters are checked against the built-in config.")
    p.add_argument("--dry-run", action="store_true",
                   help="Build URLs and report counts without downloading.")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def _verify_template(path: str, product) -> None:
    info = parse_template(path)
    log = logging.getLogger("template")
    log.info("Template %s: %d data lines; version letters=%s; bboxes=%s",
             path, info["n_data_lines"], info["version_letters"], info["bboxes"])
    params = info["params"]
    expect = {
        "SHORTNAME": product.short_name,
        "DATASET_VERSION": product.dataset_version,
        "SERVICE": product.service,
        "VERSION": product.api_version,
        "VARIABLES": product.variables,
    }
    for key, want in expect.items():
        got = params.get(key, [])
        if got and want not in got:
            log.warning("Template %s=%s differs from built-in config (%s)!",
                        key, got, want)
    if info["version_letters"] and product.version_letter not in info["version_letters"]:
        log.warning("Template version letters %s do not include configured '%s' "
                    "-- consider --version-letter.",
                    info["version_letters"], product.version_letter)


def main(argv=None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("download_imerg")

    # ProductConfig is frozen; rebuild with any overrides and pass it through.
    if args.version_letter:
        import dataclasses
        product = dataclasses.replace(_PRODUCT, version_letter=args.version_letter)
    else:
        product = _PRODUCT

    if args.template:
        _verify_template(args.template, product)

    bad_months = [m for m in args.months if not 1 <= m <= 12]
    if bad_months:
        log.error("Invalid months: %s", bad_months)
        return 2
    if args.start_year > args.end_year:
        log.error("--start-year > --end-year")
        return 2

    session = None
    if not args.dry_run:
        try:
            session = make_session(args.netrc, args.cookies)
        except EarthdataAuthError as exc:
            log.error("Authentication setup failed:\n%s", exc)
            return 1

    if args.source == "opendap":
        from imerg_download.opendap import iter_month_files as granule_iter
    else:
        from imerg_download.gesdisc import iter_month_files as granule_iter
    log.info("Download source: %s", args.source)

    summaries = []
    try:
        for region in args.regions:
            for year in range(args.start_year, args.end_year + 1):
                for month in sorted(args.months):
                    summary = download_month(
                        session, args.root, region, year, month,
                        product=product,
                        max_workers=args.max_workers,
                        retries=args.retries,
                        timeout=args.timeout,
                        dry_run=args.dry_run,
                        granule_iter=granule_iter,
                    )
                    summaries.append(summary)
    except EarthdataAuthError as exc:
        log.error("Aborting run -- Earthdata auth error:\n%s", exc)
        return 1
    except KeyboardInterrupt:
        log.warning("Interrupted by user; partial downloads are resumable.")
        return 130

    if not args.dry_run:
        total_fail = sum(s.get("failed", 0) for s in summaries)
        total_dl = sum(s.get("downloaded", 0) for s in summaries)
        log.info("ALL DONE: %d months, %d granules ok, %d failed.",
                 len(summaries), total_dl, total_fail)
        if total_fail:
            log.warning("Some granules failed; rerun the same command to retry them.")
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

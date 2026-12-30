"""Robust download logic: per-file retry/backoff + per-month orchestration."""

from __future__ import annotations

import datetime as _dt
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from .auth import EarthdataAuthError, save_cookies
from .config import PRODUCT, ProductConfig, REGIONS
from .gesdisc import MonthFile, expected_count, iter_month_files
from .manifest import month_dir, write_manifest

log = logging.getLogger(__name__)


class DownloadError(RuntimeError):
    """A non-recoverable download failure for a single file."""


# Outcomes for a single granule.
SKIPPED = "skipped"      # already present, size > 0
DOWNLOADED = "downloaded"
FAILED = "failed"


def _utcnow_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _backoff_seconds(attempt: int, base: float, cap: float,
                     retry_after: float | None) -> float:
    """Exponential backoff with full jitter, honoring a server Retry-After."""

    expo = min(cap, base ** (attempt - 1))
    wait = random.uniform(0, expo)            # full jitter -> de-synchronizes workers
    if retry_after is not None:
        wait = max(wait, retry_after)          # never poll sooner than the server asked
    return wait


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value)                    # delta-seconds form
    except ValueError:
        return None                            # HTTP-date form: ignore, use backoff


def download_file(
    session: requests.Session,
    url: str,
    dest: Path,
    *,
    retries: int = 8,
    timeout: int = 120,
    backoff_base: float = 2.0,
    backoff_cap: float = 120.0,
    chunk_size: int = 1 << 16,
) -> str:
    """Download one granule to ``dest``.

    Returns one of ``SKIPPED`` / ``DOWNLOADED``.  Raises :class:`DownloadError`
    on a non-recoverable per-file failure (e.g. persistent 404/5xx), and
    :class:`EarthdataAuthError` on 401/403 (which should abort the whole run).

    - Skips when ``dest`` already exists with size > 0 (resumable reruns).
    - Streams to a ``.part`` temp file, then atomically renames on success.
    - Retries network errors, 5xx and 429 with capped exponential backoff +
      full jitter, honoring the ``Retry-After`` header when GES DISC sends one
      (it throttles per-IP, returning 503/429 under load).
    """

    if dest.exists() and dest.stat().st_size > 0:
        return SKIPPED

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        retry_after: float | None = None
        try:
            with session.get(url, stream=True, timeout=timeout,
                             allow_redirects=True) as resp:
                status = resp.status_code

                if status in (401, 403):
                    raise EarthdataAuthError(
                        f"HTTP {status} for {dest.name}. Earthdata login failed or "
                        "the 'NASA GESDISC DATA ARCHIVE' app is not authorized.\n"
                        "Check ~/.netrc credentials and that you authorized the app at "
                        "https://urs.earthdata.nasa.gov/profile -> Applications."
                    )

                if status == 404:
                    # Granule genuinely absent for this timestamp -> don't retry.
                    raise DownloadError(f"HTTP 404 (not found) for {dest.name}: {url}")

                if status >= 500 or status == 429:
                    retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                    raise requests.HTTPError(f"HTTP {status} (server/rate limit)")

                if status != 200:
                    raise DownloadError(f"HTTP {status} for {dest.name}: {url}")

                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            fh.write(chunk)

            if tmp.stat().st_size == 0:
                raise requests.HTTPError("empty response body (0 bytes)")

            tmp.replace(dest)
            return DOWNLOADED

        except EarthdataAuthError:
            _cleanup(tmp)
            raise
        except DownloadError:
            _cleanup(tmp)
            raise
        except (requests.RequestException, OSError) as exc:
            last_err = exc
            _cleanup(tmp)
            if attempt < retries:
                wait = _backoff_seconds(attempt, backoff_base, backoff_cap, retry_after)
                log.warning("[%s] attempt %d/%d failed (%s); retrying in %.0fs",
                            dest.name, attempt, retries, exc, wait)
                time.sleep(wait)
            else:
                log.error("[%s] gave up after %d attempts (%s)",
                          dest.name, retries, exc)

    raise DownloadError(f"Failed after {retries} attempts: {dest.name} ({last_err})")


def _cleanup(tmp: Path) -> None:
    try:
        if tmp.exists():
            tmp.unlink()
    except OSError:
        pass


def download_month(
    session: requests.Session,
    root: Path | str,
    region: str,
    year: int,
    month: int,
    *,
    product: ProductConfig = PRODUCT,
    max_workers: int = 2,
    retries: int = 8,
    timeout: int = 120,
    dry_run: bool = False,
    granule_iter=iter_month_files,
) -> dict:
    """Download every granule for one region/year/month and write a manifest.

    ``granule_iter(region, year, month, product)`` yields the MonthFile list;
    defaults to the OTF subsetter (:func:`gesdisc.iter_month_files`).  Pass
    :func:`opendap.iter_month_files` to download via OPeNDAP instead -- the
    output files are interchangeable (same .SUB.nc4 basenames).

    Returns a summary dict.  Raises :class:`EarthdataAuthError` immediately if a
    download hits 401/403 (the whole run should stop and fix credentials).
    """

    if region not in REGIONS:
        raise KeyError(f"Unknown region '{region}'. Known: {sorted(REGIONS)}")

    files: list[MonthFile] = list(granule_iter(region, year, month, product))
    n_expected = expected_count(year, month)
    outdir = month_dir(root, region, year, month)
    tag = f"{region} {year:04d}-{month:02d}"

    log.info("=== %s: %d granules expected -> %s ===", tag, n_expected, outdir)

    if dry_run:
        log.info("[dry-run] %s: would download %d files. First URL:\n  %s",
                 tag, len(files), files[0].url if files else "(none)")
        return {"region": region, "year": year, "month": month,
                "expected": n_expected, "dry_run": True, "files": len(files)}

    downloaded: list[str] = []
    failed: list[str] = []

    def _job(mf: MonthFile) -> tuple[MonthFile, str | None, Exception | None]:
        dest = outdir / mf.label
        try:
            result = download_file(session, mf.url, dest,
                                  retries=retries, timeout=timeout)
            return mf, result, None
        except EarthdataAuthError:
            raise  # propagate to abort
        except DownloadError as exc:
            return mf, FAILED, exc

    n_skipped = n_new = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_job, mf): mf for mf in files}
        try:
            for fut in as_completed(futures):
                mf, result, exc = fut.result()
                if result == FAILED:
                    failed.append(mf.label)
                    log.warning("[%s] FAILED: %s (%s)", tag, mf.label, exc)
                else:
                    downloaded.append(mf.label)
                    if result == SKIPPED:
                        n_skipped += 1
                    else:
                        n_new += 1
        except EarthdataAuthError:
            for f in futures:
                f.cancel()
            raise

    save_cookies(session)

    start_label = files[0].label if files else ""
    end_label = files[-1].label if files else ""
    write_manifest(
        root, region, year, month,
        number_of_files=n_expected,
        downloaded_files=downloaded,
        failed_files=failed,
        start_time=start_label,
        end_time=end_label,
        created_at=_utcnow_iso(),
    )

    log.info("=== %s done: %d ok (%d new, %d skipped), %d failed / %d expected ===",
             tag, len(downloaded), n_new, n_skipped, len(failed), n_expected)

    return {
        "region": region, "year": year, "month": month,
        "expected": n_expected,
        "downloaded": len(downloaded), "new": n_new, "skipped": n_skipped,
        "failed": len(failed), "failed_files": failed,
    }

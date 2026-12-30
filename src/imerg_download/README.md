# IMERG Final V07 batch downloader

Downloads **GPM IMERG Final Precipitation L3 Half Hourly 0.1° V07**
(`GPM_3IMERGHH_07`), variable `Grid/precipitation`, spatially subset to the
three RainForge study regions, organised as `region/year/month`.

```
src/imerg_download/        # the package
  config.py                # regions + product constants
  gesdisc.py               # deterministic GES DISC OTF URL generation
  opendap.py               # OPeNDAP (Hyrax DAP4) URL generation  [faster]
  auth.py                  # Earthdata .netrc + ~/.urs_cookies session
  downloader.py            # retry/backoff/skip + per-month orchestration
  consolidate.py           # raw granule tree -> 1 compressed cube/region
  manifest.py              # per-month manifest.json
scripts/
  download_imerg.py        # CLI: batch download (--source otf|opendap)
  check_imerg_downloads.py # CLI: completeness check -> summary.csv
  consolidate_imerg.py     # CLI: build analysis-ready datacubes
```

## Download backends: OTF vs OPeNDAP (`--source`)

Two interchangeable backends produce the **same** `.SUB.nc4` 30×30 files in the
same tree (so skip-logic, the checker, and the consolidator all work either
way):

| `--source` | Endpoint | Speed (measured, amazon, warm session) |
|------------|----------|----------------------------------------|
| `otf` (default) | `HTTP_services.cgi` on-the-fly subsetter | 2.66 s/file (1 worker), 1.2 files/s (4 workers) |
| `opendap` | Hyrax DAP4 `.dap.nc4?dap4.ce=...` constrained slice | **1.72 s/file (1 worker), 2.4 files/s (4 workers)** |

OPeNDAP is ~**2× faster** because it serves a fixed index-based array slice
instead of regenerating a file per request. Recommended:

```bash
python scripts/download_imerg.py --regions amazon saudi europe \
    --start-year 2001 --end-year 2024 --source opendap --max-workers 4
```

Because OPeNDAP is lighter on the server, you can try `--max-workers 6`; if you
see HTTP 503 (per-IP throttling) drop back to 2–4. The downloader self-heals on
503/429 (capped exponential backoff + jitter, honoring `Retry-After`).

The URLs are **generated** (not string-substituted from one template) using the
parameters verified from your GES DISC web export
(`data/subset_GPM_3IMERGHH_07_20260611_235712_.txt`). A generated URL is
byte-for-byte identical to that export; `--template <file>` re-checks the
constants against any fresh export and warns on drift.

## 1. Configure Earthdata authentication (no credentials in the repo)

1. Register at <https://urs.earthdata.nasa.gov>. Under **Profile → Applications →
   Authorized Apps**, authorize **"NASA GESDISC DATA ARCHIVE"**.
2. Create `~/.netrc`:

   ```
   machine urs.earthdata.nasa.gov
       login YOUR_USERNAME
       password YOUR_PASSWORD
   ```

   ```bash
   chmod 600 ~/.netrc
   ```

A session cookie jar is written to `~/.urs_cookies` automatically (compatible
with the wget/curl recipes NASA documents). Override paths with `--netrc` /
`--cookies` if needed.

## 2. Smoke test — one region, one month (`amazon` 2001-01)

```bash
# Generate URLs and counts only, no download, and cross-check the web export:
python scripts/download_imerg.py --regions amazon \
    --start-year 2001 --end-year 2001 --months 1 --dry-run \
    --template data/subset_GPM_3IMERGHH_07_20260611_235712_.txt

# Real download of just amazon 2001-01 (1488 granules = 31 days * 48):
python scripts/download_imerg.py --regions amazon \
    --start-year 2001 --end-year 2001 --months 1 --max-workers 4
```

Output lands in `data/imerg_raw/amazon/2001/01/` with a `manifest.json`.
Re-running the same command **skips** any granule already present with size > 0.

## 3. Full production run — three regions, 2001–2024

```bash
python scripts/download_imerg.py \
    --regions amazon saudi europe \
    --start-year 2001 --end-year 2024 \
    --max-workers 4
```

This is large (≈ 36 region-years × 12 months × ~1440 granules). It is fully
resumable: rerun the exact command to retry anything that failed (the script
exits non-zero if any granule failed). Keep `--max-workers` low (2–4) to avoid
GES DISC throttling.

## 4. Check completeness

```bash
python scripts/check_imerg_downloads.py --root data/imerg_raw
# writes data/imerg_raw/summary.csv with columns:
#   region, year, month, status, num_files, num_zero_size_files, expected, has_manifest, note
```

Statuses: `OK`, `MISSING_MANIFEST`, `NO_FILES`, `HAS_ZERO_SIZE_FILES`,
`INCOMPLETE` (fewer files than the manifest's expected count), `MISSING_DIR`.

## 5. Regions (bounding boxes)

Stored as **(West, South, East, North)**; the GES DISC subsetter wants
**(South, West, North, East)** — conversion is automatic (`bbox_to_gesdisc`).

| region | W | S | E | N |
|--------|----|----|----|----|
| amazon | -62.0 | -4.5 | -59.0 | -1.5 |
| saudi  | 45.0  | 23.5 | 48.0  | 26.5 |
| europe | 11.5  | 49.0 | 14.5  | 52.0 |

## 6. Consolidate into an analysis-ready datacube (fast loading)

The raw tree is thousands of tiny files per region — slow to open
(`open_mfdataset` ≈ 9 s/month). Consolidate each region into **one** compressed
file, matching `data/raw/baysh_datacube_hourly.nc`
(`precipitation[time, lat, lon]`, **float32**, no int16 packing):

```bash
# hourly accumulation (mm); rate*0.5h summed per clock hour
python scripts/consolidate_imerg.py --regions amazon saudi europe \
    --freq hourly --out data/processed

# or keep native half-hourly rate (mm/hr)
python scripts/consolidate_imerg.py --regions amazon --freq native

# Zarr instead of NetCDF (lazy/chunked access for big cubes)
python scripts/consolidate_imerg.py --regions amazon --freq native --format zarr
```

Output: `data/processed/<region>_<freq>.nc`. Speedups (measured):

| step | raw granules | consolidated |
|------|--------------|--------------|
| read for consolidation (per month) | `open_mfdataset` ≈ 9 s | direct netCDF4 ≈ 1 s (**9×**) |
| downstream load (per region) | ≈ 9 s/month | **≈ 0.02 s** (**~250×**) |

Reads are serial inside a region (the HDF5 lib is not thread-safe); a full
24-year region is ~5 min. `--freq hourly` conserves mass (verified: native
accumulation total == hourly sum).

## 7. ⚠️ Units — important for downstream processing

IMERG `precipitation` is a **rate in mm/hr**, reported on each 30-minute granule.

- To get the **half-hourly accumulation (mm)** for a granule, multiply by
  **0.5** (0.5 h): `accum_mm = precip_mm_per_hr * 0.5`.
- To **aggregate to hourly (or coarser) totals**, first convert each half-hour
  granule to its accumulation (×0.5), **then** `resample(...).sum()`. Do **not**
  sum the raw mm/hr rates directly.

The downloader performs **no unit conversion** — it stores the native subset
files as delivered by GES DISC.

## 8. Notes

- Source filenames are `...V07B.HDF5`; all granules in the verified record are
  `V07B`. If NASA ever reissues a segment with a different letter, pass
  `--version-letter X`.
- 401/403 → Earthdata login / app-authorization problem (the script aborts with
  guidance). 404 → that specific granule is absent on the server (logged, run
  continues). 5xx / network errors → retried up to `--retries` (default 5) with
  exponential backoff.

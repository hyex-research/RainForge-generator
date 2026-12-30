"""Static configuration for the IMERG downloader: product constants and the
three study regions.

Region bounding boxes are stored in the (west, south, east, north) convention
the user supplied.  Note that the GES DISC OTF subsetter expects BBOX in
(south, west, north, east) order -- the conversion lives in
:func:`bbox_to_gesdisc`, so callers never need to juggle the ordering.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Region:
    """A study region with its bounding box in (W, S, E, N) order (degrees)."""

    name: str
    west: float
    south: float
    east: float
    north: float

    @property
    def bbox_wsen(self) -> tuple[float, float, float, float]:
        return (self.west, self.south, self.east, self.north)


# --- The three 3x3 degree study regions (W, S, E, N) -----------------------
# (Each box is 3 degrees on a side -> 30 x 30 cells at 0.1 deg resolution.)
REGIONS: dict[str, Region] = {
    "amazon": Region("amazon", west=-62.0, south=-4.5, east=-59.0, north=-1.5),
    "saudi": Region("saudi", west=45.0, south=23.5, east=48.0, north=26.5),
    "europe": Region("europe", west=11.5, south=49.0, east=14.5, north=52.0),
    # Nested domains around the Saudi box, same centre (46.5 E, 25.0 N), for the
    # domain-size experiment (experiment A, 2026-10-12): 6 x 6 and 9 x 9 degrees.
    "saudi6": Region("saudi6", west=43.5, south=22.0, east=49.5, north=28.0),
    "saudi9": Region("saudi9", west=42.0, south=20.5, east=51.0, north=29.5),
    # The same nested domains around the Amazon box (60.5 W, 3.0 S) and the
    # Europe box (13.0 E, 50.5 N), added 2026-12-02 to repeat experiment A in
    # the wet tropical and temperate climates.
    "amazon6": Region("amazon6", west=-63.5, south=-6.0, east=-57.5, north=0.0),
    "amazon9": Region("amazon9", west=-65.0, south=-7.5, east=-56.0, north=1.5),
    "europe6": Region("europe6", west=10.0, south=47.5, east=16.0, north=53.5),
    "europe9": Region("europe9", west=8.5, south=46.0, east=17.5, north=55.0),
}


@dataclass(frozen=True)
class ProductConfig:
    """Constants that identify the GPM IMERG Final HH V07 product on GES DISC.

    These were extracted (and verified) from a working GES DISC web-export
    links file.  ``version_letter`` is the only field that has historically
    varied across the IMERG record; for Final V07 it is "B" throughout, but it
    is configurable here / via the CLI in case NASA ever reissues a segment.
    """

    short_name: str = "GPM_3IMERGHH"
    dataset_version: str = "07"
    service: str = "L34RS_GPM"
    api_version: str = "1.02"
    variables: str = "precipitation"
    out_format: str = "nc4/"        # urlencodes to nc4%2F (matches template)
    version_letter: str = "B"        # the "V07B" suffix in source filenames
    base_url: str = "https://gpm1.gesdisc.eosdis.nasa.gov/daac-bin/OTF/HTTP_services.cgi"
    data_prefix: str = "/data/GPM_L3/GPM_3IMERGHH.07"  # server-side path root


PRODUCT = ProductConfig()

# 48 half-hour granules per day (00:00, 00:30, ... 23:30).
SLOTS_PER_DAY = 48


def bbox_to_gesdisc(region: Region) -> str:
    """Return the BBOX string in the GES DISC (S, W, N, E) order.

    Example for amazon -> ``-4.5,-62.0,-1.5,-59.0`` which urlencodes to the
    ``BBOX=-4.5%2C-62%2C-1.5%2C-59`` seen in the verified template.
    """

    return f"{region.south},{region.west},{region.north},{region.east}"


def _fmt(value: float) -> str:
    """Drop a trailing ``.0`` so e.g. -62.0 -> '-62' (cosmetic, matches GES DISC)."""

    if value == int(value):
        return str(int(value))
    return str(value)


def bbox_to_gesdisc_compact(region: Region) -> str:
    """Like :func:`bbox_to_gesdisc` but trims integer-valued floats.

    Matches the exact spelling in the GES DISC web export (``-4.5,-62,-1.5,-59``).
    Functionally identical to the verbose form once urlencoded; provided so
    generated URLs are byte-for-byte comparable to the template.
    """

    return ",".join(
        _fmt(v) for v in (region.south, region.west, region.north, region.east)
    )

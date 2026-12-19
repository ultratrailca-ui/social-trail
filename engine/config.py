"""Static configuration for the Crystal Mountain forecast engine.

Everything site-specific lives here so it is easy to review and change.
Values marked VERIFY should be checked against the provider's station metadata
before they are trusted (they come from public descriptions, not an API call).
"""
from __future__ import annotations

from dataclasses import dataclass, field

FT_PER_M = 3.28084
TZ = "America/Los_Angeles"


@dataclass(frozen=True)
class Site:
    key: str            # "base" | "mid" | "summit"
    name: str
    elev_ft: int
    lat: float
    lon: float
    nwac_station: str   # NWAC station name, used by the NWAC adapter
    notes: str = ""

    @property
    def elev_m(self) -> int:
        return round(self.elev_ft / FT_PER_M)


SITES: dict[str, Site] = {
    "base": Site("base", "Base", 4540, 46.9355, -121.4745, "Crystal Base"),
    # VERIFY: Campbell Basin elevation and coordinates against NWAC station metadata.
    "mid": Site("mid", "Campbell Basin", 5830, 46.9310, -121.4950, "Campbell Basin",
                notes="Elevation approximate until NWAC metadata is confirmed."),
    "summit": Site("summit", "Summit", 6830, 46.9283, -121.5045, "Crystal Summit"),
}


@dataclass(frozen=True)
class Snotel:
    triplet: str        # NRCS AWDB station triplet "id:state:network"
    name: str
    elev_ft: int


SNOTEL_STATIONS = [
    Snotel("642:WA:SNTL", "Morse Lake", 5400),
    Snotel("418:WA:SNTL", "Corral Pass", 5800),
    # VERIFY: Cayuse Pass station number in the AWDB station list before enabling.
    Snotel("1085:WA:SNTL", "Cayuse Pass", 5260),
]


@dataclass(frozen=True)
class Model:
    key: str            # our name in the archive
    openmeteo_id: str   # Open-Meteo `models=` id
    label: str
    max_lead_h: int
    role: str = "member"  # "baseline" for the model we must beat


# Deterministic models pulled through Open-Meteo for prototyping.
# Swap any of these for a direct GRIB adapter later without touching the rest.
MODELS: list[Model] = [
    Model("nbm", "ncep_nbm_conus", "NBM (National Blend)", 168, role="baseline"),
    Model("hrrr", "ncep_hrrr_conus", "HRRR 3 km", 48),
    Model("gfs", "gfs_global", "GFS", 168),
    Model("ecmwf", "ecmwf_ifs025", "ECMWF IFS", 168),
    Model("gem", "gem_seamless", "Canadian GEM/HRDPS", 168),
]

# Ensembles (members are summarized to quantiles before storage).
ENSEMBLES = [
    Model("gefs", "gfs025", "GEFS (31 members)", 168),
    Model("eps", "ecmwf_ifs025", "ECMWF ENS (51 members)", 168),
]

HOURLY_VARS = [
    "temperature_2m",          # °F
    "relative_humidity_2m",    # %
    "precipitation",           # in (liquid equivalent)
    "snowfall",                # in (model's own snow-to-liquid ratio)
    "freezing_level_height",   # ft (not every model provides it)
    "wind_speed_10m",          # mph
    "wind_gusts_10m",          # mph
    "wind_direction_10m",      # deg
    "visibility",              # ft
]
ENSEMBLE_VARS = ["temperature_2m", "snowfall", "precipitation", "wind_gusts_10m"]

# Leads we keep in the archive: hourly to 48 h, 3-hourly to 72 h, 6-hourly to 168 h.
def keep_lead(h: int) -> bool:
    return h <= 48 or (h <= 72 and h % 3 == 0) or (h <= 168 and h % 6 == 0)


# Lead-time buckets used for bias statistics.
LEAD_BUCKETS = [(0, 12), (12, 24), (24, 48), (48, 72), (72, 120), (120, 168)]


def lead_bucket(h: float) -> str:
    for lo, hi in LEAD_BUCKETS:
        if lo <= h < hi:
            return f"{lo}-{hi}"
    return "168+"


@dataclass
class BiasSettings:
    window_days: int = 45          # trailing window for statistics
    shrink_k: float = 20.0         # pairs needed before a correction is half-trusted
    min_pairs: int = 10            # below this, no correction at all
    snow_ratio_clip: tuple = (0.4, 2.5)
    snow_pad_in: float = 1.0       # stabilizes ratios when totals are small


@dataclass
class EngineSettings:
    data_dir: str = "data"
    site_out: str = "site/forecast.json"
    bias: BiasSettings = field(default_factory=BiasSettings)
    # Probability thresholds shown on the cards (inches of new snow).
    snow_thresholds: tuple = (3, 6, 12)

"""USDA NRCS SNOTEL observations through the AWDB REST API (public, no key).

Elements: WTEQ (snow water equivalent, in), SNWD (snow depth, in),
TOBS (observed air temperature, °F), PREC (accumulated precipitation, in).
Docs: https://wcc.sc.egov.usda.gov/awdbRestApi/swagger-ui/index.html
"""
from __future__ import annotations

from datetime import date

import pandas as pd
import requests

from ..config import SNOTEL_STATIONS

URL = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/data"
ELEMENTS = {"WTEQ": "swe_in", "SNWD": "snow_depth_in", "TOBS": "temperature_2m", "PREC": "precip_accum_in"}
COLUMNS = ["source", "station", "site", "obs_time", "var", "value", "qc"]


class SnotelAdapter:
    def __init__(self, session: requests.Session | None = None, duration: str = "HOURLY"):
        self.http = session or requests.Session()
        self.duration = duration  # "HOURLY" or "DAILY"

    def fetch(self, start: date, end: date) -> pd.DataFrame:
        params = {
            "stationTriplets": ",".join(s.triplet for s in SNOTEL_STATIONS),
            "elements": ",".join(ELEMENTS),
            "duration": self.duration,
            "beginDate": f"{start:%Y-%m-%d}",
            "endDate": f"{end:%Y-%m-%d}",
            "periodRef": "END",
        }
        r = self.http.get(URL, params=params, timeout=60)
        r.raise_for_status()
        return parse_awdb(r.json())


def parse_awdb(payload: list[dict]) -> pd.DataFrame:
    names = {s.triplet: s.name for s in SNOTEL_STATIONS}
    rows = []
    for st in payload or []:
        trip = st.get("stationTriplet")
        for el in st.get("data", []):
            code = el.get("stationElement", {}).get("elementCode")
            var = ELEMENTS.get(code)
            if not var:
                continue
            for v in el.get("values", []):
                if v.get("value") is None:
                    continue
                rows.append(("snotel", names.get(trip, trip), None, v["date"], var, float(v["value"]), "raw"))
    return pd.DataFrame(rows, columns=COLUMNS)

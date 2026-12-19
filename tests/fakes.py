"""Synthetic Open-Meteo responses for offline tests. Not real weather."""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from engine.adapters.openmeteo import ENSEMBLE_URL, OpenMeteoAdapter
from engine.config import ENSEMBLE_VARS, HOURLY_VARS


def _series(var: str, n: int, rng, elev_m: float, scale: float = 1.0):
    t = np.arange(n)
    if var == "temperature_2m":
        return (30 - (elev_m - 1384) * 0.0115 + 3 * np.sin(t / 24 * 2 * np.pi) + rng.normal(0, .5, n)).round(1)
    if var == "relative_humidity_2m":
        return np.clip(90 + rng.normal(0, 5, n), 40, 100).round()
    if var == "precipitation":
        return (np.clip(rng.normal(.02, .03, n), 0, None) * scale).round(3)
    if var == "snowfall":
        return (np.clip(rng.normal(.25, .3, n), 0, None) * scale).round(2)
    if var == "freezing_level_height":
        return (1500 + rng.normal(0, 100, n)).round()
    if var == "visibility":
        return (5000 + rng.normal(0, 500, n)).round()
    if var == "wind_direction_10m":
        return rng.uniform(200, 300, n).round()
    return np.abs(rng.normal(15, 5, n)).round(1)


class FakeOpenMeteo(OpenMeteoAdapter):
    def __init__(self, start: datetime, seed: int = 1):
        super().__init__(session=None)
        self.start = start
        self.seed = seed

    def _get(self, url, params):
        rng = np.random.default_rng(self.seed + int(params["latitude"] * 1000) % 97)
        hours = int(params["forecast_hours"])
        times = [(self.start + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(hours)]
        h = {"time": times}
        if url == ENSEMBLE_URL:
            for var in ENSEMBLE_VARS:
                h[var] = _series(var, hours, rng, params["elevation"]).tolist()
                for k in range(1, 10):
                    h[f"{var}_member{k:02d}"] = _series(var, hours, rng, params["elevation"], rng.uniform(.5, 1.5)).tolist()
        else:
            for mid in params["models"].split(","):
                for var in HOURLY_VARS:
                    vals = _series(var, hours, rng, params["elevation"]).tolist()
                    if mid == "ncep_hrrr_conus":
                        vals = vals[:48] + [None] * (hours - 48)
                    h[f"{var}_{mid}"] = vals
        return {"hourly": h}

"""Observation cleaning before anything is used for training.

* despike_depth  – snow-depth sensors jump (birds, settling, sonic echoes off
                   falling snow). Drop jumps that are too big for one hour or
                   that reverse within a few hours.
* gauge_catch_correction – precipitation gauges catch too little snow in
                   wind. Phase 1 ships a simple, clearly provisional catch-
                   efficiency curve; Phase 2 calibrates it against SNOTEL SWE.
* daily_new_snow – 24 h new snow from cleaned depth when a station has no
                   board/interval reading.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def despike_depth(s: pd.Series, max_jump_in: float = 6.0, reverse_h: int = 3) -> pd.Series:
    """Return depth with spikes set to NaN (index must be hourly timestamps)."""
    s = s.astype(float).copy()
    d = s.diff()
    bad = d.abs() > max_jump_in
    # Jump up then back down (or down then up) within `reverse_h` hours.
    for lag in range(1, reverse_h + 1):
        back = s.shift(-lag) - s
        bad |= (d.abs() > 2) & (np.sign(back) == -np.sign(d)) & (back.abs() >= 0.7 * d.abs())
    s[bad] = np.nan
    return s.interpolate(limit=reverse_h, limit_area="inside")


def gauge_catch_correction(precip_in: pd.Series, wind_mph: pd.Series, temp_f: pd.Series) -> pd.Series:
    """PROVISIONAL undercatch fix: scale solid precip up as wind rises.

    Catch efficiency CE = 1 / (1 + 0.04 * wind_mph) for snow (T <= 30 °F),
    blended linearly to CE = 1 for rain (T >= 36 °F). Coefficients are
    placeholders until Phase 2 fits them against SNOTEL SWE changes.
    """
    w = wind_mph.clip(lower=0).fillna(0)
    solid = ((36 - temp_f) / 6).clip(0, 1).fillna(0)
    ce_snow = 1 / (1 + 0.04 * w)
    ce = solid * ce_snow + (1 - solid)
    return precip_in / ce


def daily_new_snow(depth_hourly: pd.Series, day_end_hour: int = 6) -> pd.Series:
    """24 h new snow ending at `day_end_hour` local, from cleaned depth.

    Uses the rise from the window's minimum to its end-of-window value, which
    is robust to settlement during the window. Never negative.
    """
    s = despike_depth(depth_hourly).dropna()
    if s.empty:
        return pd.Series(dtype=float)
    shifted = s.copy()
    shifted.index = shifted.index - pd.Timedelta(hours=day_end_hour)
    out = {}
    for day, w in shifted.groupby(shifted.index.date):
        if len(w) < 18:  # need most of the day
            continue
        out[pd.Timestamp(day) + pd.Timedelta(days=1, hours=day_end_hour)] = max(0.0, w.iloc[-1] - w.min())
    return pd.Series(out, dtype=float)


def wet_bulb_f(temp_f: np.ndarray | float, rh: np.ndarray | float) -> np.ndarray:
    """Stull (2011) wet-bulb approximation, °F in/out."""
    t = (np.asarray(temp_f, dtype=float) - 32) * 5 / 9
    r = np.clip(np.asarray(rh, dtype=float), 5, 100)
    tw = (t * np.arctan(0.151977 * np.sqrt(r + 8.313659)) + np.arctan(t + r) - np.arctan(r - 1.676331)
          + 0.00391838 * r ** 1.5 * np.arctan(0.023101 * r) - 4.686035)
    return tw * 9 / 5 + 32


def snow_fraction(temp_f, rh) -> np.ndarray:
    """Share of precipitation falling as snow, from wet-bulb temperature.

    All snow at Tw <= 33 °F, all rain at Tw >= 36 °F, linear between.
    Phase 2 replaces this with a snow level from the model's wet-bulb
    freezing level and the measured base-to-summit lapse rate.
    """
    tw = wet_bulb_f(temp_f, rh)
    return np.clip((36 - tw) / 3, 0, 1)

"""Bias correction (simple model output statistics).

For every model x site x lead bucket we learn the systematic error over a
trailing window:

* temperature: additive bias  (forecast - observed), °F
* snowfall:    multiplicative ratio on 24 h totals  (observed / forecast)

Both are shrunk toward "no correction" when there are few pairs, so the
engine starts out as the raw models and earns its corrections over time.
Rows from sample data sources are never used.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .config import BiasSettings, lead_bucket
from .qc import daily_new_snow

REAL_OBS_SOURCES = {"nwac", "snotel", "resort_page", "manual"}
DAY_END_HOUR = 6  # 24 h windows end at 6 AM local (before first chair)


def _shrink(value: float, n: int, k: float, neutral: float) -> float:
    return neutral + (value - neutral) * n / (n + k)


def temperature_pairs(fc: pd.DataFrame, obs: pd.DataFrame) -> pd.DataFrame:
    f = fc[fc["var"] == "temperature_2m"][["model", "site", "valid_time", "lead_h", "value"]]
    o = obs[(obs["var"] == "temperature_2m") & obs["source"].isin(REAL_OBS_SOURCES) & obs["site"].notna()]
    o = o.assign(valid_time=pd.to_datetime(o["obs_time"]).dt.floor("h").dt.strftime("%Y-%m-%dT%H:%M"))
    o = o.groupby(["site", "valid_time"], as_index=False)["value"].mean().rename(columns={"value": "obs"})
    f = f.assign(valid_time=pd.to_datetime(f["valid_time"]).dt.strftime("%Y-%m-%dT%H:%M"))
    p = f.merge(o, on=["site", "valid_time"])
    p["err"] = p["value"] - p["obs"]
    p["bucket"] = p["lead_h"].map(lead_bucket)
    return p


def observed_daily_snow(obs: pd.DataFrame) -> pd.DataFrame:
    """24 h new snow per site ending 6 AM: station board if present, else depth rise."""
    o = obs[obs["source"].isin(REAL_OBS_SOURCES) & obs["site"].notna()]
    out = []
    for site, g in o.groupby("site"):
        board = g[g["var"] == "new_snow_24h_in"]
        if not board.empty:
            t = pd.to_datetime(board["obs_time"])
            sel = board[t.dt.hour == DAY_END_HOUR]
            for _, r in sel.iterrows():
                out.append((site, pd.Timestamp(r["obs_time"]).floor("h"), float(r["value"])))
            continue
        depth = g[g["var"] == "snow_depth_in"]
        if depth.empty:
            continue
        s = pd.Series(depth["value"].to_numpy(float), index=pd.to_datetime(depth["obs_time"]).dt.floor("h"))
        s = s[~s.index.duplicated()].sort_index().asfreq("h")
        for end, v in daily_new_snow(s, DAY_END_HOUR).items():
            out.append((site, end, v))
    return pd.DataFrame(out, columns=["site", "window_end", "obs"])


def forecast_daily_snow(fc: pd.DataFrame) -> pd.DataFrame:
    """Each run's 24 h snowfall for windows ending 6 AM, tagged by lead at window end."""
    f = fc[fc["var"] == "snowfall"].copy()
    f["vt"] = pd.to_datetime(f["valid_time"])
    f["window_end"] = (f["vt"] - pd.Timedelta(hours=DAY_END_HOUR + 1)).dt.floor("D") + pd.Timedelta(days=1, hours=DAY_END_HOUR)
    g = f.groupby(["run_time", "model", "site", "window_end"]).agg(fc=("value", "sum"), n=("value", "size"), lead=("lead_h", "max"))
    g = g[g["n"] >= 20].reset_index()  # need (nearly) the whole window inside the run
    g["bucket"] = g["lead"].map(lead_bucket)
    return g


def compute_bias(fc: pd.DataFrame, obs: pd.DataFrame, now: datetime, cfg: BiasSettings) -> pd.DataFrame:
    """Return one row per (model, site, var, bucket) with n, raw stat and shrunk correction."""
    cols = ["model", "site", "var", "bucket", "n", "raw_stat", "correction", "mae"]
    if fc.empty or obs.empty:
        return pd.DataFrame(columns=cols)
    since = now - timedelta(days=cfg.window_days)
    fc = fc[pd.to_datetime(fc["valid_time"]) >= pd.Timestamp(since).tz_localize(None)]
    rows = []

    tp = temperature_pairs(fc, obs)
    for (m, s, b), g in tp.groupby(["model", "site", "bucket"]):
        n, mean = len(g), float(g["err"].mean())
        corr = _shrink(mean, n, cfg.shrink_k, 0.0) if n >= cfg.min_pairs else 0.0
        rows.append((m, s, "temperature_2m", b, n, round(mean, 3), round(corr, 3), round(float(g["err"].abs().mean()), 3)))

    fs, osn = forecast_daily_snow(fc), observed_daily_snow(obs)
    if not fs.empty and not osn.empty:
        sp = fs.merge(osn, on=["site", "window_end"])
        lo, hi = cfg.snow_ratio_clip
        for (m, s, b), g in sp.groupby(["model", "site", "bucket"]):
            n = len(g)
            ratio = (g["obs"].sum() + cfg.snow_pad_in) / (g["fc"].sum() + cfg.snow_pad_in)
            corr = float(np.clip(_shrink(ratio, n, cfg.shrink_k / 2, 1.0), lo, hi)) if n >= max(3, cfg.min_pairs // 3) else 1.0
            mae = float((g["fc"] - g["obs"]).abs().mean())
            rows.append((m, s, "snowfall", b, n, round(float(ratio), 3), round(corr, 3), round(mae, 3)))

    return pd.DataFrame(rows, columns=["model", "site", "var", "bucket", "n", "raw_stat", "correction", "mae"])


def apply_bias(fc: pd.DataFrame, bias: pd.DataFrame) -> pd.DataFrame:
    """Add a `corrected` column to a forecast frame."""
    fc = fc.copy()
    fc["bucket"] = fc["lead_h"].map(lead_bucket)
    fc["corrected"] = fc["value"]
    if bias is None or bias.empty:
        return fc
    b = bias.set_index(["model", "site", "var", "bucket"])["correction"]
    key = list(zip(fc["model"], fc["site"], fc["var"], fc["bucket"]))
    corr = pd.Series([b.get(k, np.nan) for k in key], index=fc.index)
    t = (fc["var"] == "temperature_2m") & corr.notna()
    fc.loc[t, "corrected"] = fc.loc[t, "value"] - corr[t]
    s = (fc["var"] == "snowfall") & corr.notna()
    fc.loc[s, "corrected"] = fc.loc[s, "value"] * corr[s]
    return fc

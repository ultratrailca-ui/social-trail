"""Turn the latest archived run into site/forecast.json for the web page.

Phase 1 blend (a placeholder for the skill-weighted blend in step 6):
  * each bias-corrected deterministic model counts as 2 pseudo-members
  * each ensemble contributes its P10/P25/P50/P75/P90 storm totals as
    5 pseudo-members, scaled by the snow correction of its parent model
Ranges are the 10th/50th/90th percentiles of that pooled set.

Per-elevation snow in Phase 1: the model's liquid precipitation x the
model's own snow ratio x the share falling as snow at that elevation (from
the bias-corrected temperature and humidity). Phase 2 replaces the share
with a fitted snow level and the ratio with a Crystal-fitted snow-to-liquid
ratio.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EngineSettings, MODELS, SITES
from .qc import snow_fraction

WINDOWS = [24, 48, 72]

# Season-stable denominators, used only when the logged report didn't capture them.
DEFAULT_TOTALS = {"lifts": 11, "trails": 85, "acres": 2600}


def _num(v):
    """Logged values are floats; show whole numbers without a trailing .0."""
    f = float(v)
    return int(f) if f.is_integer() else round(f, 1)


def resort_block(report: dict | None) -> dict | None:
    """Shape the latest logged resort report for the web page.

    `report` is {"date": "YYYY-MM-DD", "fields": {field: value}} as read from the
    resort_reports archive. Returns None when there's nothing usable, so the site
    keeps its built-in snapshot.
    """
    if not report or not report.get("fields"):
        return None
    f = report["fields"]
    snow = {}
    for out_k, in_k in (("base_24h", "base_24h_in"), ("base_48h", "base_48h_in"),
                        ("season", "base_season_total_in"), ("base_depth", "base_depth_in"),
                        ("mid_today", "mid_today_in"), ("mid_2day", "mid_2day_in"), ("mid_3day", "mid_3day_in")):
        if f.get(in_k) is not None:
            snow[out_k] = _num(f[in_k])
    openc = {}
    for name in ("lifts", "trails", "acres"):
        o = f.get(f"{name}_open")
        if o is None:
            continue
        t = f.get(f"{name}_total", DEFAULT_TOTALS[name])
        openc[name] = [int(float(o)), int(float(t))]
    if not snow and not openc:
        return None
    return {"report_date": report["date"], "snow": snow, "open": openc}


def _wq(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    o = np.argsort(values)
    v, w = values[o], weights[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, c, v))


def site_snow_hourly(det: pd.DataFrame) -> pd.DataFrame:
    """Hourly site snow per model: snowfall x share falling as snow at this elevation."""
    piv = det.pivot_table(index=["model", "lead_h", "valid_time"], columns="var", values="corrected").reset_index()
    for c in ("snowfall", "temperature_2m", "relative_humidity_2m"):
        if c not in piv:
            piv[c] = np.nan
    frac = snow_fraction(piv["temperature_2m"].fillna(30), piv["relative_humidity_2m"].fillna(90))
    piv["site_snow"] = piv["snowfall"].fillna(0) * frac
    piv["snow_frac"] = frac
    return piv


def summarize_site(site_key: str, det: pd.DataFrame, ens: pd.DataFrame, snow_corr: dict, cfg: EngineSettings) -> dict:
    hourly = site_snow_hourly(det)
    out = {"windows": []}
    for W in WINDOWS:
        vals, wts, contrib = [], [], {}
        for m, g in hourly.groupby("model"):
            g = g[(g["lead_h"] > 0) & (g["lead_h"] <= W)]
            if g.empty or g["lead_h"].max() < W * 0.9:
                continue  # model doesn't reach this far (e.g. HRRR beyond 48 h)
            tot = float(g["site_snow"].sum())
            contrib[m] = round(tot, 1)
            vals += [tot, tot]
            wts += [1.0, 1.0]
        # Ensemble snowfall is grid-level (same at every elevation), so scale it by the
        # share of the deterministic models' snow that survives at this elevation.
        win = hourly[(hourly["lead_h"] > 0) & (hourly["lead_h"] <= W)]
        grid = float(win["snowfall"].sum())
        elev_share = float(win["site_snow"].sum()) / grid if grid > 0.05 else 1.0
        e = ens[(ens["var"] == "cum_snowfall") & (ens["lead_h"] == W)]
        probs = {}
        for m, g in e.groupby("model"):
            parent = "ecmwf" if m == "eps" else "gfs"
            k = snow_corr.get(parent, 1.0) * elev_share
            for stat in ("p10", "p25", "p50", "p75", "p90"):
                r = g[g["stat"] == stat]
                if not r.empty:
                    vals.append(float(r["value"].iloc[0]) * k)
                    wts.append(1.0)
            for thr in cfg.snow_thresholds:
                # exceedance of thr after scaling == exceedance of thr / k before scaling;
                # interpolate between the stored grid thresholds
                grid_thr = sorted(int(s[3:]) for s in g["stat"] if s.startswith("pge"))
                if not grid_thr or k <= 0:
                    continue
                pts = {t: float(g[g["stat"] == f"pge{t}"]["value"].iloc[0]) for t in grid_thr}
                x = thr / k
                xs, ys = [0] + grid_thr, [1.0] + [pts[t] for t in grid_thr]
                probs.setdefault(thr, []).append(float(np.interp(x, xs, ys, right=0.0)))
        if not vals:
            continue
        v, w = np.array(vals), np.array(wts)
        det_vals = [x for x in contrib.values()]
        prob = {}
        for thr in cfg.snow_thresholds:
            pe = probs.get(thr, [])
            pd_ = [1.0 if x >= thr else 0.0 for x in det_vals]
            allp = pe * 2 + pd_  # ensembles weigh more than single deterministic runs
            if allp:
                prob[str(thr)] = round(100 * float(np.mean(allp)))
        out["windows"].append({
            "hours": W,
            "p10": round(_wq(v, w, 0.10), 1), "p50": round(_wq(v, w, 0.50), 1), "p90": round(_wq(v, w, 0.90), 1),
            "prob_ge": prob, "models": contrib,
        })

    t = det[(det["var"] == "temperature_2m") & (det["lead_h"] > 0) & (det["lead_h"] <= 24)]
    if not t.empty:
        med = t.groupby("lead_h")["corrected"].median()
        out["temp_f"] = {"low": round(float(med.min())), "high": round(float(med.max()))}
    precip = hourly[(hourly["lead_h"] > 0) & (hourly["lead_h"] <= 24) & (hourly["snowfall"] > 0.01)]
    if not precip.empty:
        share = float(precip["snow_frac"].mean())
        out["precip_type"] = "snow" if share > 0.85 else "rain" if share < 0.15 else "mix"
        out["snow_share"] = round(share, 2)
    else:
        out["precip_type"] = "none"
    g = det[(det["var"] == "wind_gusts_10m") & (det["lead_h"] > 0) & (det["lead_h"] <= 24)]
    if not g.empty:
        out["gust_max_mph"] = round(float(g.groupby("model")["value"].max().median()))
    fl = det[(det["var"] == "freezing_level_height") & (det["lead_h"] > 0) & (det["lead_h"] <= 24)]
    if not fl.empty:
        out["freezing_level_ft"] = {"min": int(fl["value"].min() // 100 * 100), "max": int(fl["value"].max() // 100 * 100)}
    return out


def build(fc_latest: pd.DataFrame, ens_latest: pd.DataFrame, bias: pd.DataFrame, status: dict,
          cfg: EngineSettings, now: datetime, resort: dict | None = None) -> dict:
    snow_corr_by_site = {}
    if bias is not None and not bias.empty:
        sb = bias[(bias["var"] == "snowfall") & (bias["bucket"].isin(["24-48", "12-24", "0-12"]))]
        for (s, m), g in sb.groupby(["site", "model"]):
            snow_corr_by_site.setdefault(s, {})[m] = float(g["correction"].mean())
    sites = {}
    for key, site in SITES.items():
        det = fc_latest[fc_latest["site"] == key]
        ens = ens_latest[ens_latest["site"] == key] if not ens_latest.empty else ens_latest
        if det.empty:
            continue
        s = summarize_site(key, det, ens, snow_corr_by_site.get(key, {}), cfg)
        s.update(name=site.name, elev_ft=site.elev_ft)
        sites[key] = s
    payload = {
        "generated_at": now.isoformat(timespec="minutes"),
        "phase": 1,
        "status": status,
        "sites": sites,
        "limits": ("Our edge is the next 0–72 hours. Beyond about 5 days this forecast is close to the raw "
                   "ensembles. Snow amounts are bias-corrected only once enough observations have been logged."),
        "models": {m.key: m.label for m in MODELS},
    }
    block = resort_block(resort)
    if block:
        payload["resort"] = block
    return payload


def write(payload: dict, path: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=1))
    return p

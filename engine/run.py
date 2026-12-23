"""The hourly job: log everything, recompute biases, publish forecast.json.

    python -m engine.run                # normal hourly run
    python -m engine.run --offline F    # replay a saved Open-Meteo response (tests/dev)

Each step is independent: if one source fails, the others still log and the
status block in forecast.json says what failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import traceback
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from . import bias as biasmod
from . import publish
from .adapters.nwac import make_nwac_adapter
from .adapters.openmeteo import OpenMeteoAdapter
from .adapters.snotel import SnotelAdapter
from .config import ENSEMBLES, MODELS, SITES, TZ, EngineSettings
from .store import Store

log = logging.getLogger("engine")


def _fingerprint(df: pd.DataFrame) -> str:
    return hashlib.sha1(df[["valid_time", "var", "value"]].to_csv(index=False).encode()).hexdigest()[:16]


def _load_state(store: Store) -> dict:
    p = store.state_path()
    return json.loads(p.read_text()) if p.exists() else {}


def _save_state(store: Store, state: dict) -> None:
    p = store.state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, indent=1))


def log_forecasts(store: Store, om: OpenMeteoAdapter, run_time: datetime, state: dict) -> dict:
    """Store each model's run only when it changed since the last stored copy."""
    report = {"stored": [], "unchanged": [], "failed": []}
    fps = state.setdefault("fingerprints", {})
    for site in SITES.values():
        try:
            det = om.fetch_deterministic(site, MODELS, run_time)
        except Exception as e:
            report["failed"].append(f"{site.key}: {e}")
            continue
        for m, g in det.groupby("model"):
            k = f"{m}:{site.key}"
            fp = _fingerprint(g)
            if fps.get(k) == fp:
                report["unchanged"].append(k)
                continue
            store.append("forecasts", g)
            fps[k] = fp
            report["stored"].append(k)
        try:
            store.append("ensembles", om.fetch_ensemble(site, ENSEMBLES, run_time))
        except Exception as e:
            report["failed"].append(f"ensemble {site.key}: {e}")
    return report


def log_observations(store: Store, now: datetime) -> dict:
    status = {}
    nwac = make_nwac_adapter()
    try:
        df = nwac.fetch(now - timedelta(hours=6), now)
        store.append("observations", df.drop(columns=["site"]).assign(site=df["site"]) if not df.empty else df)
        status["nwac"] = "sample data (no API access yet)" if getattr(nwac, "source", "") == "nwac_sample" else "live"
    except Exception as e:
        status["nwac"] = f"failed: {e}"
    try:
        df = SnotelAdapter().fetch((now - timedelta(days=2)).date(), now.date())
        store.append("observations", df)
        status["snotel"] = "live"
    except Exception as e:
        status["snotel"] = f"failed: {e}"
    return status


def latest_resort(store: Store, now: datetime) -> dict | None:
    """Most recent logged resort report, as {"date", "fields": {field: value}}."""
    df = store.read("resort_reports", now - timedelta(days=14), now)
    if df.empty:
        return None
    df = df[df["report_date"] == df["report_date"].max()]
    return {"date": str(df["report_date"].iloc[0]), "fields": dict(zip(df["field"], df["value"]))}


def latest_run(store: Store, now: datetime) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Most recent stored run per model/site (runs are stored only when changed)."""
    fc = store.read("forecasts", now - timedelta(days=2), now)
    if not fc.empty:
        last = fc.groupby(["model", "site"])["run_time"].transform("max")
        fc = fc[fc["run_time"] == last]
        # re-base leads on the current hour so all models line up
        rt = pd.Timestamp(now.replace(tzinfo=None)).floor("h")
        fc = fc.assign(lead_h=((pd.to_datetime(fc["valid_time"]) - rt) / pd.Timedelta(hours=1)).round().astype(int))
        fc = fc[fc["lead_h"] >= 0]
    ens = store.read("ensembles", now - timedelta(days=1), now)
    if not ens.empty:
        ens = ens[ens["run_time"] == ens["run_time"].max()]
    return fc, ens


def run(cfg: EngineSettings | None = None, now: datetime | None = None, om: OpenMeteoAdapter | None = None,
        skip_obs: bool = False) -> dict:
    cfg = cfg or EngineSettings()
    tz = ZoneInfo(TZ)
    now = (now or datetime.now(tz)).replace(minute=0, second=0, microsecond=0)
    naive_now = now.replace(tzinfo=None)
    store = Store(cfg.data_dir)
    state = _load_state(store)
    status = {"run_at": now.isoformat(timespec="minutes"), "sources": {}}

    try:
        rep = log_forecasts(store, om or OpenMeteoAdapter(), naive_now, state)
        status["sources"]["models"] = "live (Open-Meteo)" if not rep["failed"] else f"partial: {'; '.join(rep['failed'])}"
    except Exception:
        status["sources"]["models"] = "failed"
        log.error(traceback.format_exc())
    if not skip_obs:
        status["sources"].update(log_observations(store, naive_now))
    status["sources"].setdefault("resort_report", "logged daily by `engine.cli report`")
    _save_state(store, state)

    fc_hist = store.read("forecasts", naive_now - timedelta(days=cfg.bias.window_days + 7), naive_now)
    obs_hist = store.read("observations", naive_now - timedelta(days=cfg.bias.window_days + 1), naive_now)
    b = biasmod.compute_bias(fc_hist, obs_hist, naive_now, cfg.bias) if not fc_hist.empty else pd.DataFrame()
    status["corrections_active"] = bool(not b.empty and ((b["correction"] != 0) & (b["var"] == "temperature_2m")).any()
                                        or not b.empty and ((b["correction"] != 1) & (b["var"] == "snowfall")).any())
    status["archive_days"] = store.days_of_archive()
    if not b.empty:
        b.to_csv(store.root / "bias_latest.csv", index=False)

    fc, ens = latest_run(store, naive_now)
    fc = biasmod.apply_bias(fc, b)
    payload = publish.build(fc, ens, b, status, cfg, now, resort=latest_resort(store, naive_now))
    publish.write(payload, cfg.site_out)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="site/forecast.json")
    ap.add_argument("--skip-obs", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    p = run(EngineSettings(data_dir=a.data, site_out=a.out), skip_obs=a.skip_obs)
    print(json.dumps(p["status"], indent=1))


if __name__ == "__main__":
    main()

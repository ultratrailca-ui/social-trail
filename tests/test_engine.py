import json
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from engine import bias as biasmod
from engine import qc
from engine.adapters import resort
from engine.adapters.nwac import NwacSampleAdapter
from engine.config import ENSEMBLES, MODELS, SITES, BiasSettings, EngineSettings
from engine.run import run
from engine.store import Store
from tests.fakes import FakeOpenMeteo

T0 = datetime(2026, 12, 19, 6)


def test_store_is_idempotent(tmp_path):
    s = Store(tmp_path)
    df = pd.DataFrame([{"source": "nwac", "station": "x", "site": "base", "obs_time": "2026-12-19T06:00", "var": "t", "value": 1.0}])
    s.append("observations", df)
    s.append("observations", df.assign(value=2.0))
    out = s.read("observations", date(2026, 12, 19), date(2026, 12, 19))
    assert len(out) == 1 and out["value"].iloc[0] == 2.0


def test_parse_deterministic_units_and_leads():
    om = FakeOpenMeteo(T0)
    df = om.fetch_deterministic(SITES["summit"], MODELS, T0)
    assert set(df["model"]) == {m.key for m in MODELS}
    assert df[df["model"] == "hrrr"]["lead_h"].max() <= 48
    fl = df[df["var"] == "freezing_level_height"]["value"]
    assert fl.median() > 3000  # converted from meters to feet
    assert not df[(df["lead_h"] > 72) & (df["lead_h"] % 6 != 0)].shape[0]  # sparse leads beyond 72 h


def test_parse_ensemble_has_cumulative_quantiles():
    df = FakeOpenMeteo(T0).fetch_ensemble(SITES["base"], ENSEMBLES, T0)
    cum = df[(df["var"] == "cum_snowfall") & (df["lead_h"] == 48)]
    p = cum.set_index(["model", "stat"])["value"]
    for m in ("gefs", "eps"):
        assert p[(m, "p10")] <= p[(m, "p50")] <= p[(m, "p90")]
        assert 0 <= p[(m, "pge6")] <= 1


def _obs_from_forecast(fc, offset, source="nwac"):
    t = fc[(fc["var"] == "temperature_2m")].drop_duplicates(["site", "valid_time"])
    return pd.DataFrame({"source": source, "station": "s", "site": t["site"], "obs_time": t["valid_time"],
                         "var": "temperature_2m", "value": t["value"] - offset, "qc": "raw"})


def test_temperature_bias_is_learned_and_shrunk():
    fc = FakeOpenMeteo(T0).fetch_deterministic(SITES["base"], MODELS[:1], T0)
    obs = _obs_from_forecast(fc, offset=3.0)  # model runs 3 °F warm
    b = biasmod.compute_bias(fc, obs, T0 + timedelta(days=1), BiasSettings(shrink_k=20))
    row = b[(b["var"] == "temperature_2m") & (b["bucket"] == "24-48")].iloc[0]
    assert row["raw_stat"] == pytest.approx(3.0, abs=1e-6)
    assert 0 < row["correction"] < 3.0  # shrunk toward zero
    fixed = biasmod.apply_bias(fc, b)
    t = fixed[(fixed["var"] == "temperature_2m") & (fixed["lead_h"] == 30)]
    assert (t["corrected"] < t["value"]).all()


def test_sample_observations_never_train():
    fc = FakeOpenMeteo(T0).fetch_deterministic(SITES["base"], MODELS[:1], T0)
    obs = _obs_from_forecast(fc, offset=3.0, source="nwac_sample")
    b = biasmod.compute_bias(fc, obs, T0 + timedelta(days=1), BiasSettings())
    assert b.empty


def test_snow_ratio_from_board_readings():
    rows, obs = [], []
    for d in range(20):
        start = T0 + timedelta(days=d)
        for h in range(24):
            vt = start + timedelta(hours=h + 1)
            rows.append({"run_time": (start - timedelta(hours=12)).isoformat(), "model": "nbm", "site": "summit",
                         "valid_time": vt.strftime("%Y-%m-%dT%H:%M"), "lead_h": 13 + h, "var": "snowfall", "value": 0.5})
        obs.append({"source": "nwac", "station": "s", "site": "summit",
                    "obs_time": (start + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M"), "var": "new_snow_24h_in",
                    "value": 6.0, "qc": "raw"})  # model says 12", station saw 6"
    b = biasmod.compute_bias(pd.DataFrame(rows), pd.DataFrame(obs), T0 + timedelta(days=21), BiasSettings())
    r = b[b["var"] == "snowfall"].iloc[0]
    assert r["raw_stat"] == pytest.approx((120 + 1) / (240 + 1), rel=1e-3)
    assert 0.5 < r["correction"] < 1.0


def test_despike_removes_sensor_jump():
    idx = pd.date_range("2026-12-19", periods=10, freq="h")
    s = pd.Series([40, 40.2, 40.4, 55, 40.8, 41, 41.1, 41.3, 41.5, 41.6], index=idx)
    out = qc.despike_depth(s)
    assert out.max() < 42


def test_snow_fraction_by_wet_bulb():
    assert qc.snow_fraction(25, 90) == pytest.approx(1)
    assert qc.snow_fraction(42, 95) == pytest.approx(0)


def test_resort_report_parser():
    text = ('BASE\nMID-MOUNTAIN\nSUMMIT\n26\n°F\n°C\n\nSNOW\n\n34\nIN\nCM\n\nBASE\n\nSeason Total: 93"\n\n'
            'Last 24 Hour: 16"\n\nLast 48 Hour: 17"\n\n16"\nTODAY\n18"\n2-DAY\n20"\n3-DAY\n93"\nSEASON TOTAL\n'
            '47 / 85\nOPEN TRAILS\n8 / 11\nOPEN LIFTS\n1585 / 2600\nACRES OF OPEN TERRAIN')
    df = resort.parse_report_text(text, date(2026, 12, 19)).set_index("field")["value"]
    assert df["base_24h_in"] == 16 and df["mid_3day_in"] == 20 and df["base_depth_in"] == 34 and df["lifts_open"] == 8
    with pytest.raises(resort.ReportParseError):
        resort.parse_report_text("nothing here", date(2026, 12, 19))


def test_resort_report_parser_captures_totals():
    text = "8 / 11\nOPEN LIFTS\n56 / 85\nOPEN TRAILS\n1500 / 2600\nACRES OF OPEN TERRAIN"
    df = resort.parse_report_text(
        'Season Total: 129"\nLast 24 Hour: 0"\n0"\nTODAY\n' + text, date(2026, 12, 23)
    ).set_index("field")["value"]
    assert df["lifts_open"] == 8 and df["lifts_total"] == 11
    assert df["trails_total"] == 85 and df["acres_total"] == 2600


def test_run_publishes_latest_resort_report(tmp_path):
    cfg = EngineSettings(data_dir=str(tmp_path / "data"), site_out=str(tmp_path / "site/forecast.json"))
    fields = {"base_24h_in": 0, "base_48h_in": 8, "base_season_total_in": 129, "base_depth_in": 46,
              "mid_today_in": 0, "mid_2day_in": 10, "mid_3day_in": 32,
              "lifts_open": 8, "lifts_total": 11, "trails_open": 56, "trails_total": 85,
              "acres_open": 1500, "acres_total": 2600}
    Store(cfg.data_dir).append("resort_reports", pd.DataFrame(
        [("2026-12-19", f, float(v), "resort_page") for f, v in fields.items()],
        columns=["report_date", "field", "value", "source"]))
    run(cfg, now=T0, om=FakeOpenMeteo(T0), skip_obs=True)
    saved = json.loads((tmp_path / "site/forecast.json").read_text())
    r = saved["resort"]
    assert r["report_date"] == "2026-12-19"
    assert r["snow"]["base_48h"] == 8 and r["snow"]["season"] == 129 and r["snow"]["mid_3day"] == 32
    assert r["open"]["lifts"] == [8, 11] and r["open"]["trails"] == [56, 85] and r["open"]["acres"] == [1500, 2600]


def test_run_without_resort_report_omits_block(tmp_path):
    cfg = EngineSettings(data_dir=str(tmp_path / "data"), site_out=str(tmp_path / "site/forecast.json"))
    run(cfg, now=T0, om=FakeOpenMeteo(T0), skip_obs=True)
    saved = json.loads((tmp_path / "site/forecast.json").read_text())
    assert "resort" not in saved  # site falls back to its built-in snapshot


def test_sample_nwac_is_labeled():
    df = NwacSampleAdapter().fetch(T0, T0 + timedelta(hours=3))
    assert set(df["source"]) == {"nwac_sample"} and set(df["site"]) == set(SITES)


def test_end_to_end_run_writes_forecast(tmp_path):
    cfg = EngineSettings(data_dir=str(tmp_path / "data"), site_out=str(tmp_path / "site/forecast.json"))
    p = run(cfg, now=T0, om=FakeOpenMeteo(T0), skip_obs=True)
    saved = json.loads((tmp_path / "site/forecast.json").read_text())
    assert saved["phase"] == 1 and set(saved["sites"]) == {"base", "mid", "summit"}
    w = saved["sites"]["summit"]["windows"]
    assert [x["hours"] for x in w] == [24, 48, 72]
    for x in w:
        assert x["p10"] <= x["p50"] <= x["p90"]
    assert "hrrr" not in w[2]["models"]  # HRRR stops at 48 h
    assert saved["status"]["corrections_active"] is False
    # second identical run stores nothing new for deterministic models
    run(cfg, now=T0, om=FakeOpenMeteo(T0), skip_obs=True)
    st = json.loads((tmp_path / "data/state.json").read_text())
    assert len(st["fingerprints"]) == len(MODELS) * len(SITES)

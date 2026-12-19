# Crystal Mountain forecast engine: Phase 1

Crystal-specific snow and temperature forecasts for three elevations
(Base 4,540', Campbell Basin about 5,830', Summit 6,830'). It takes the free public
models, logs everything every hour, and corrects the models against what
Crystal's stations actually measured.

## What's in here

| Path | What it does |
|---|---|
| `engine/config.py` | Sites, SNOTEL stations, models and settings, all in one place |
| `engine/adapters/openmeteo.py` | NBM, HRRR, GFS, ECMWF, GEM plus GEFS/ECMWF ensembles, per elevation |
| `engine/adapters/nwac.py` | NWAC stations: real API client (placeholder endpoint), **labeled sample data**, optional backfill |
| `engine/adapters/snotel.py` | Morse Lake, Corral Pass and Cayuse Pass through the NRCS AWDB API (no key) |
| `engine/adapters/resort.py` | Daily resort snow report: parser plus manual entry |
| `engine/store.py` | Archive as daily gzipped CSV files on the `engine-data` branch. Idempotent, and an unchanged model run isn't stored twice |
| `engine/qc.py` | Depth-sensor despiking, provisional gauge undercatch fix, wet-bulb rain/snow split |
| `engine/bias.py` | Per model × elevation × lead-time bias: additive for temperature, ratio for 24 h snow, shrunk toward "no correction" until enough pairs exist |
| `engine/publish.py` | Phase 1 blend gives P10/P50/P90 and odds of 3"/6"/12", written to `crystal/forecast.json` |
| `engine/run.py` | The hourly job |
| `.github/workflows/` | Hourly engine run plus a daily resort-report log (GitHub Actions, free) |
| `crystal/index.html` | The page. It reads `forecast.json` from the same folder |

## Set up (about 10 minutes)

1. Copy everything into the Social Trail repo, so the page is served at `social-trail.com/crystal/`.
2. Under **Settings → Actions → General → Workflow permissions**, allow "Read and write".
3. Under **Actions → forecast-engine**, choose **Run workflow** once. After that it runs every hour.
4. Run the tests locally: `pip install -r engine/requirements.txt && python -m pytest -q`

## What I need from you

| Item | Why | Where |
|---|---|---|
| **NWAC API access** (token + API docs) | The ground truth for corrections. Until then, NWAC rows are labeled sample data and are **never** used to train | Email forecasters@nwac.us. Then add repo secrets `NWAC_API_TOKEN` and `NWAC_API_URL`, and adjust `FIELD_MAP` and `_request` in `nwac.py` to match their docs |
| OK on the resort report | The daily job loads the resort's page once a day with a headless browser | Check the resort's site terms. If you'd rather not automate it, log by hand: `python -m engine.cli report --base-24h 16 --season 93 ...` |
| Cayuse Pass SNOTEL number | `1085` is unverified | Look it up in the NRCS station list and fix `config.py` |
| Campbell Basin coordinates and elevation | Approximate until confirmed | NWAC station metadata |
| *(optional)* An Open-Meteo commercial key | The free API is for non-commercial use. If the site makes money, you'll need a key or direct GRIB downloads | open-meteo.com/en/pricing |

Nothing else needs a key. SNOTEL, Open-Meteo (non-commercial) and GitHub Actions are free.

## How the corrections switch on

- **Day 0:** the cards show the raw blend, and the page says so ("Raw model blend · not yet corrected").
- **About 1–2 weeks after real NWAC data starts:** temperature corrections pass the minimum of 10 pairs and start to apply. They reach about half strength at 20 pairs.
- **About 3–6 weeks:** snow ratio corrections apply per model and elevation. NBM's high bias (it was running about twice the other models on Dec 19) is the first thing they should shrink.
- **Historical backfill:** the corrections can start right away if you backfill past NWAC data, which the optional `NwacPackageBackfill` in `nwac.py` does. HRRR and NBM history comes from the AWS archives (Phase 1b).

## Next phases
- **Phase 2:** snow level from wet-bulb freezing level plus the measured base-to-summit temperature drop; a snow-to-liquid ratio fitted from SNOTEL; Powder Score; wind-hold risk; crust and fog.
- **Phase 3:** skill-weighted blend by weather pattern (700 mb flow), a LightGBM layer, and a public scorecard against NBM and OpenSnow.

Limits: the edge is the next 0–72 hours. Past about 5 days this forecast is close to the raw ensembles.

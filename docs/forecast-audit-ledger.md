# Forecast audit ledger

`model.forecast_ledger.ForecastLedger` is a small SQLite-backed journal for pre-match 1X2 predictions. It is independent of the Streamlit UI and bookmaker polling code so it can be integrated incrementally without silently changing live behavior.

## Minimal example

```python
from datetime import datetime, timezone
from model.forecast_ledger import ForecastLedger

ledger = ForecastLedger("data/forecast_audit.sqlite")
ledger.record_prediction(
    forecast_key="provider-fixture-id:model-v1:2026-10-15T10:00Z",
    fixture_id="provider-fixture-id",
    home_team="Home FC",
    away_team="Away FC",
    league="Example League",
    model_version="13.3.1",
    forecast_at=datetime.now(timezone.utc),
    kickoff_at=datetime(2026, 10, 15, 18, tzinfo=timezone.utc),
    probabilities={"H": 0.50, "D": 0.28, "A": 0.22},
    entry_odds={"H": 2.05, "D": 3.4, "A": 4.0},
    odds_source="bookmaker-name",
)

# Only call after a verified final result is available.
ledger.settle(
    "provider-fixture-id:model-v1:2026-10-15T10:00Z",
    "H",
    home_score=2,
    away_score=1,
    closing_odds={"H": 1.95, "D": 3.5, "A": 4.2},
    closing_odds_source="bookmaker-name",
)
print(ledger.metrics())
```

## Data integrity rules

- Forecast timestamps and kickoff timestamps must include a timezone; timestamps are stored in UTC.
- Probabilities must contain exactly `H`, `D`, `A`, each in [0, 1], and sum to 1.
- `forecast_key` is an idempotency key. Repeating it returns the existing row; it does not overwrite the original prediction.
- A settled result cannot be changed to a conflicting result. Supplied scores must agree with the result label.
- Unsettled rows are excluded from evaluation metrics.
- Keep the key stable for retries, but use a new key when intentionally recording a new forecast revision.

## Metrics and interpretation

`metrics()` returns sample size, multiclass Brier score (sum of squared errors across the three outcomes), log loss, top-class accuracy and a mean odds-movement diagnostic where both entry and closing prices are available. The odds diagnostic averages entry/closing-price ratios across matched 1X2 selections; it is **not** bet-level CLV unless the caller separately identifies and evaluates the actual selection placed.

## Live pre-match market comparison

Each completed scan can append an observation to `forecast_market_snapshots` when the model and all three SStats prices from one named bookmaker are available before kickoff. The three quotes must share a receipt timestamp within 30 minutes of the model prediction. Both input timestamps and the recording time are stored in UTC. The existing immutable forecast supplies the fixture identity and confirmed final score, so repeated scans require no additional score lookups. Older forecasts without this evidence are excluded.

Model Lab groups observations by time from availability of both inputs to kickoff. Each group uses the latest eligible observation per fixture. It compares multiclass Brier and Log Loss for the stored model, proportional no-margin market probabilities, and the same fixed blend weights as the historical walk-forward report. Differences against the market include a matchday-clustered interval when at least 100 fixtures and 20 matchdays are present. Favorite calibration shows the number of matches in each probability band and the observed frequency from 50 matches per band. These measures are exploratory. Use a later untouched period to validate any weight selected from them.

The audit ZIP includes the observations and their linked forecast rows. The encrypted SQLite backup captures the same table automatically.

## Learning from past errors

`model.error_learner.OnlineErrorLearner` adds an opt-in probability calibration layer. It looks at prior forecasts grouped into probability bins, compares predicted frequencies with observed outcomes, applies shrinkage toward the original probabilities, caps the size of corrections, and renormalizes H/D/A to sum to 1.

```python
from model.error_learner import OnlineErrorLearner

learner = OnlineErrorLearner(ledger, min_bin_samples=30)
report = learner.calibrate(
    {"H": 0.50, "D": 0.28, "A": 0.22},
    as_of=prediction_time,
    league="Example League",
)
calibrated_probabilities = report["probabilities"]
print(report["history_n"], report["bin_counts"], report["correction_applied"])
```

The `as_of` cutoff is mandatory. Both the historical prediction and its settlement must be earlier than the cutoff, preventing future-result leakage. With too few observations in a probability bin, the layer leaves that outcome's probability unchanged. The optional `evaluate()` method compares raw and calibrated Brier/log-loss scores in an expanding-window chronological diagnostic.

This is a first step toward learning from mistakes, not automatic retraining of the full model. It should remain opt-in until it improves metrics on an untouched, chronological holdout and is connected to the live prediction path. Never use the same matches both to tune the correction and to claim unbiased final performance.


## Auditable learning service

`model.learning_service.ForecastLearningService` coordinates the ledger and the
online calibrator. It keeps the original model probabilities in the forecast
ledger and stores the served probabilities plus the learning report in a
separate `forecast_learning_decisions` table in the same SQLite database.
Repeated calls with the same forecast key return the original decision instead
of recalculating it after later results arrive.

Example integration from a caller that already has model probabilities:

```python
from datetime import datetime, timezone
from model.forecast_ledger import ForecastLedger
from model.learning_service import ForecastLearningService

ledger = ForecastLedger("data/forecast_audit.sqlite")
learning = ForecastLearningService(ledger, enabled=False, min_history=100)
decision = learning.forecast(
    forecast_key="provider:fixture-id:model-v1",
    fixture_id="provider:fixture-id",
    home_team="Home FC",
    away_team="Away FC",
    model_version="model-v1",
    probabilities={"H": 0.50, "D": 0.28, "A": 0.22},
    forecast_at=datetime.now(timezone.utc),
    kickoff_at=kickoff_datetime,  # timezone-aware, and later than forecast_at
    league="league-code",
)
served_probabilities = decision["probabilities"]
```

Important operating rules:

- The live scanner records one calibration decision for each new primary-model
  forecast. Independent LLM forecasts are excluded from the primary-model
  calibration history.
- The live integration runs in shadow mode and keeps `enabled=False`; candidate
  corrected probabilities are stored separately from raw and served values.
- Automatic promotion for future forecasts requires at least 200 eligible,
  settled shadow decisions and at least 1% relative improvement in both Brier
  score and Log Loss. Until then, original probabilities remain unchanged.
- A caller must only settle a match after checking a trusted provider's final
  status and score. `settle_verified` requires a non-empty source label, but
  the caller remains responsible for actually verifying the provider response.
- The service only adjusts probabilities; it does not retrain the underlying
  Poisson/Elo model weights and does not establish positive betting ROI.
- Use a persistent file-backed SQLite database, not `:memory:`, for this
  multi-connection workflow. Back up the audit database and keep forecast keys
  stable and unique per fixture/model snapshot.


## Live scanner integration

The live scanner stores main-model forecasts, independent AI forecasts, market
recommendations, verified results, retry state and calibration decisions in the
same `DB_FILE` SQLite database. Each scan writes new immutable pre-kickoff
predictions with idempotent keys. After a scan, the app attempts an encrypted
Secret Gist backup; while the app is open, the backup fragment also checks for
changed data periodically. The app restores the remote copy only when the local
database is empty. No forecast rows are intentionally pruned.

When a fixture is confirmed FT, result synchronization attaches the verified
score to the forecast and market ledgers. The live scanner uses prior settled
**main-model** forecasts for calibration. LLM forecasts remain separate and are
not mixed into that history. Each new main-model forecast stores its immutable
raw probabilities, candidate shadow probabilities and calibration report in
`forecast_learning_decisions`. Candidate probabilities are used in future scan
calculations only after the chronological promotion gate passes.

Automatic calibration promotion requires at least 200 eligible settled shadow
decisions and at least 1% relative improvement in **both** Brier score and Log
Loss. This adjusts probabilities only; it does not retrain the underlying
Poisson/Elo weights, change Value/Edge gates, or change staking rules.

# Research notes: football prediction model improvements

Date reviewed: 2026-10-31

This review compares public repositories for methodology and reproducible evaluation. It does not establish that any model will be profitable on live betting markets. Repository-reported results are self-reported and may use different leagues, time windows, and data sources.

## Five useful open-source references

1. **[MatchBench](https://github.com/Dr-yato/MatchBench)** — transparent benchmark of Pi-ratings, Dixon–Coles, gradient-boosted trees, calibrated stacking, and chronological backtesting. Useful lesson: compare models on the same chronological fixtures and retain proper scoring rules, not just accuracy.
2. **[yukunai/football-predictor](https://github.com/yukunai/football-predictor)** — Dixon–Coles score model with Elo prior correction, calibration, data-quality checks, prediction audits, and rolling-origin backtests. Useful lesson: monitor source freshness and league-specific reliability, and abstain when data is thin or stale.
3. **[Luis-ntonio/Match_Prediction](https://github.com/Luis-ntonio/Match_Prediction)** — Elo, rolling form, rest days, Poisson ratings, XGBoost, probability calibration, seed ensembles, and walk-forward evaluation. Its README reports that calibration/ensembling improved log loss slightly while accuracy stayed flat, a useful reminder that probability quality can improve without higher hit rate.
4. **[kenRedco/football-predictor](https://github.com/kenRedco/football-predictor)** — Poisson/XGBoost ensemble for 1X2, O/U 2.5 and BTTS, evaluated with walk-forward splits and proper metrics. Useful lesson: score each market independently and do not infer BTTS or total performance from 1X2 accuracy.
5. **[callumfm/dixon-coles](https://github.com/callumfm/dixon-coles)** — time-decayed Dixon–Coles, shrinkage for teams with little history, xG blending, and chronological tuning. Useful lesson: recent matches and xG can help, but every weight must be validated on later fixtures.

## Changes adapted to NEURO BET PRO

- Added betting/market_math.py with proportional de-vigging for a **complete, coherent** set of decimal prices. Missing or invalid prices fail closed rather than being guessed.
- Updated 1X2 value screening to blend the model probability conservatively toward the complete line's no-vig market probability when all three prices exist. Single-price/manual quotes keep the previous conservative fallback.
- Applied the same paired-price de-vigging to the virtual portfolio's O/U 2.5 and BTTS Yes/No calculations when both sides are available.
- Added offline unit tests for normalization, invalid/partial lines, probability blending, and value-screen integration.
- Preserved the existing chronological walk-forward framework, Dixon–Coles engine, temporal weighting, xG ablation, calibration, and market benchmark rather than replacing them with a second incompatible model.

## Deliberately not copied or enabled

- No third-party repository was copied wholesale. Methods were adapted to this project's existing interfaces.
- No extra heavyweight ML dependency or remote data scraper was added just because a reference project uses it.
- No claimed accuracy uplift or profit claim is made without running a matched historical evaluation on this application's data.
- Live odds from different bookmakers must not be mixed into one synthetic line for de-vigging. The current normalization is only valid when the supplied prices are a coherent market line.
- A model-market blend weight of 0.40 is a conservative existing policy, not a fitted optimum. It should be tuned only on chronological out-of-fold predictions and then frozen before the final holdout.

## Verification checklist

1. Run python -m compileall -q .
2. Run python -m unittest discover -s tests -v.
3. Compare the existing engine and candidate configuration on identical walk-forward fixtures using log loss, Brier score, RPS, and confidence intervals.
4. Check 1X2, O/U 2.5 and BTTS separately. The current BTTS path is prospective virtual/paper-trading only: a dedicated historical BTTS calibration and model-vs-market validation gate has not yet been implemented, so it is experimental and must not be treated as validated betting advice.
5. Verify the odds-source metadata and actual API coverage in the deployed app. GitHub CI cannot validate provider credentials or live feed coverage.

## References

- MatchBench: https://github.com/Dr-yato/MatchBench
- yukunai/football-predictor: https://github.com/yukunai/football-predictor
- Match_Prediction: https://github.com/Luis-ntonio/Match_Prediction
- kenRedco/football-predictor: https://github.com/kenRedco/football-predictor
- callumfm/dixon-coles: https://github.com/callumfm/dixon-coles

## Squad valuations and 1X2 · December 2026

The test joined 8,906 fixtures in the five leading leagues by competition, date, both team names and the full-time score. Value was the sum of all 11 players in the previous league match within 35 days. Each estimate had to predate the predicted match date and be at most a year old. Fixtures missing either complete XI or the Bet365 line were excluded from paired comparisons. The recorded starters for the predicted match were evaluated separately because this archive gives no team-sheet publication time.

A multinomial residual model used the log home/away value ratio, clipped to ±3, its absolute value and an intercept. The calibration-only control used the same fit with an intercept alone. Training used 5,123 matches before July 2024. The 2024/25 development period had 1,325 matches. The 2025/26 holdout had 1,605. The 95% interval for the added value feature was estimated with 10,000 resampled matchdays. Accuracy gained 0.75 pp over the calibration-only control, with an interval of −0.33 to +1.85 pp. At the same budget of 71 selections per model, both versions hit 56.

The comparison also covered the bookmaker line, CatBoost, simple Elo and retraining CatBoost on more recent seasons. The candidate with squad values lowered 1X2 hit rate when added to CatBoost or the bookmaker line on the full matched holdout. The public dataset has player valuations through 12 June 2026. A live valuation feature requires a maintained source and another pre-match comparison. [Transfermarkt dataset](https://github.com/dcaribou/transfermarkt-datasets) · [Football-Data archive](https://www.football-data.co.uk/data.php)

## Opponent-adjusted Poisson · December 2026

The new 1X2 experiment fits attack and defence jointly within each competition. A team's goals are evaluated against the defensive strength of its actual opponents. Home and away have separate scoring rates. The fit gives completed games a 450-day half-life, shrinks team effects toward league averages, and converts expected goals to 1X2 with the existing Dixon–Coles score matrix. It uses no odds or lineup features.

The 2024/25 development season was used to compare recency and shrinkage settings. The public test then used later matches in E0, D1, I1, SP1 and F1. Each forecast used results from strictly earlier calendar days. All four predictors below cover the same matches on which the new model had enough weighted history for both teams. The archived odds do not carry a provider capture timestamp.

| Predictor | 1X2 accuracy | Brier | Log Loss |
|---|---:|---:|---:|
| Existing model | 49.35% | 0.60601 | 1.01413 |
| Opponent-adjusted Poisson | 53.04% | 0.58783 | 0.98758 |
| Existing CatBoost | 52.48% | 0.59360 | 0.99669 |
| Bet365, margin removed | 53.96% | 0.57894 | 0.97426 |

The public test covered 2,300 matches from the 2025/26 season and the available 2026/27 archive through December 7. The paired accuracy gain was 3.70 percentage points, with a matchday-bootstrap 95% interval of +2.25 to +5.17 points. Among the 818 matches where the existing model's highest probability was in [40%, 50%), accuracy went from 45.84% to 48.66%.

The scanner now records original candidate forecasts alongside new main-model rows. Model Lab compares them on a common pre-match timestamp, kickoff and confirmed score. Its report shows the overall cohort and matches where the baseline's highest probability was in [40%, 50%). This experiment is a parallel prediction stream.

- [Maher, Modelling association football scores](https://doi.org/10.1111/j.1467-9574.1982.tb00782.x)
- [Ley, Van de Wiele and Van Eetvelde, comparison of maximum likelihood football ratings](https://doi.org/10.1177/1471082X18817650)
- [penaltyblog](https://github.com/martineastwood/penaltyblog) and [footBayes](https://github.com/LeoEgidi/footBayes)
- [Football-Data archive](https://www.football-data.co.uk/data.php)

### Match selection at comparable coverage

On the same 2,300 public holdout matches, the opponent-adjusted model produced 51 hits in 59 matches at a 75% cutoff. Requiring both models to agree and reach 70% produced 66 hits in 81 matches. The 81 strongest Poisson picks alone produced 70 hits. A league-and-probability-bucket reliability correction, fit only on games before July 2024, produced 53 hits in 61 matches at its 75% cutoff. The strongest 61 unadjusted Poisson picks produced 52 hits. The result supports measuring selection separately from model accuracy and comparing rules at equal volume. [Football-Data archive](https://www.football-data.co.uk/data.php) · [Selective classification and coverage](https://arxiv.org/abs/1705.08500)

Model Lab records coverage and confirmed results for three fixed rules on matched pre-kickoff forecasts: main model ≥75%, Poisson ≥75%, and the same outcome with both model estimates ≥70%. The upcoming list shows the latter two groups. A reused SStats ID with conflicting fixture identities or kickoff times is excluded from paired evaluation. The league correction remains a research result.

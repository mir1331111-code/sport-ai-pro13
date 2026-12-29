# Sport-AI-Pro13

Football match probability forecasting with a Poisson/Dixon–Coles score model, Elo, team form, head-to-head adjustments, probability calibration, and an append-only forecast ledger.

[Проверка сканера, показанных прогнозов и сравнение шести вариантов 1X2](docs/SCAN_AUDIT.md)

[Рейтинг команд для 1X2 и проверка на исторических матчах](docs/TEAM_RATINGS.md)

[Прогноз по форме команд и повторная проверка первого показа](docs/TEAM_FORM.md)

## LLM provider routing and API-key trust

LLM requests are sent directly from the app host to the endpoint shown for the selected provider over HTTPS. The app does **not** route user LLM API keys through an author-controlled proxy. The default Groq provider uses Groq's official OpenAI-compatible endpoint, `https://api.groq.com/openai/v1`; other providers use their configured provider endpoints. The selected provider receives the API key and prompt content, so review that provider's own terms and privacy policy before enabling it. Do not enter credentials for a provider unless you trust that provider.

## API key persistence

Keys entered in the sidebar are saved separately in `.neuro_secrets.json` with owner-only file permissions on the app host. They are not written into `neuro_local.json`, synced through the portfolio Gist, or included in downloaded backups; `.gitignore` excludes the local secret file. If the host uses an ephemeral filesystem or the app is redeployed/restarted, use the host's environment variables or Streamlit Secrets for durable configuration. Re-enter UI-only keys once after upgrading if the earlier version already removed them from portfolio state.

### Лицензия и проверка сборки

Код распространяется по [MIT](LICENSE). Для внешних данных и API действуют условия их поставщиков.

CI проверяет каждый отслеживаемый файл Python, включая тесты. Лимит составляет 1 500 строк с учётом комментариев и пустых строк. Локально проверка запускается командой `python scripts/check_size.py` после `git add`.

Четыре готовые модели и архива доступны в [GitHub Releases](https://github.com/mir1331111-code/sport-ai-pro13/releases/tag/weights-2026-12-29). После клонирования запустите `python -m model.assets` из корня проекта. Загрузчик проверяет SHA-256 по [манифесту](model/SHA256SUMS) и сохраняет файлы в `.model-cache/`. На запущенном сервере модели также загружаются по первому обращению. Для автономного запуска заранее заполните кэш. При несовпадении хеша файл отклоняется.

Для повторного обучения модели формы см. [инструкцию](docs/TEAM_FORM.md). Команда `python -m scripts.train_team_form` требует локального архива матчей и CatBoost. Остальные три файла восстанавливаются из релиза. При обновлении создавайте новый тег с проверенными JSON и SHA256SUMS, меняйте TAG в `model/assets.py` и манифест в одном коммите. Старые релизы нужны для воспроизведения прежних запусков.

### Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for the Streamlit Community Cloud setup, `App.py` entrypoint, and SStats key setup.

### Context pipeline and additional markets

Context enrichment and confidence gates are implemented in [`data/context_history.py`](data/context_history.py), [`model/context_model.py`](model/context_model.py), and the [walk-forward market validation guide](docs/WALK_FORWARD_MARKET_VALIDATION.md). Historical CSV upload validation is in [`data/history_import.py`](data/history_import.py).

# Model evaluation and xG ablation

Run a leakage-safe chronological evaluation on historical CSV-like records:

```python
import csv
from model.walk_forward import walk_forward_compare

with open("matches.csv", newline="", encoding="utf-8-sig") as f:
    report = walk_forward_compare(list(csv.DictReader(f)))
print(report)
```

Required match fields are `Date`, `Div`, `HomeTeam`, `AwayTeam`, `FTHG`, and `FTAG` (common aliases are accepted). The evaluator sorts by date and forecasts all matches on a calendar date before adding any result from that date.

The core xG report has three arms:
- `baseline`: goals-only, equal-weight history, fixed league rho.
- `temporal_goals_only`: goals-only with temporal weighting and league-specific rho.
- `candidate`: the same temporal model plus historical xG where enough data exists.

The `feature_ablation` section adds four matched arms using identical fixtures, temporal weighting, league rho and xG history: the full candidate, candidate without H2H, candidate without rest-day adjustments, and candidate without both features. The `full_minus_without_*` values are paired differences with fixture-bootstrap 95% confidence intervals. Negative Brier/log-loss differences favor keeping the feature; positive differences favor removing it. This gives a direct basis for deleting unhelpful complexity instead of assuming the feature helps.

**Use `xg_delta_vs_same_temporal_model` to isolate the xG contribution.** Lower Brier and log loss are better; higher top-class accuracy is better. `xg_rows_available` counts input rows with paired xG, while `xg_forecasts_used` counts forecasts where the engine actually enabled the xG blend after its league/team sample thresholds. `xg_usage_share` is the enabled share in that walk-forward run. If no xG data is present, candidate and temporal-goals-only arms must match.

The model accepts paired fields such as `HxG`/`AxG`, `home_xg`/`away_xg`, and `xG`/`xGA`. Values outside 0–8 or malformed values are ignored. The blend requires at least 30 paired league xG observations and at least four same-venue team observations; its weight grows conservatively with sample size. xG is ingested only after each match's forecast, never from the fixture being predicted.

**Feed limitation:** the seasonal CSV loader preserves source columns, but it does not manufacture xG. Coverage therefore depends on the actual CSV fields; standard football-data.co.uk seasons often provide goals and odds but not a complete xG history. The live fixture providers in this app do not currently supply a verified, consistent pre-match xG history. The report should be run on a dataset with genuine historical xG values before xG is enabled as a claimed improvement. No model gain is claimed by the presence of this feature alone.

For a model promotion decision, use an untouched later-period holdout and, where available, compare with pre-kickoff bookmaker probabilities. This diagnostic walk-forward is not a profit guarantee.


## Fixed Holdout Model Lab v1

Run a reproducible 1X2 holdout with one fixed bookmaker source:

~~~bash
python -m model.holdout path/to/top5_history.csv \
  --holdout-start YYYY-MM-DD \
  --holdout-end YYYY-MM-DD \
  --market-source B365 \
  --output-dir reports/model_lab
~~~

The command writes JSON, Markdown, P1/X/P2 reliability SVGs and a fail-closed
`model-lab-v1-gate.json` promotion marker consumed by scanner automation. See
[docs/MODEL_LAB.md](docs/MODEL_LAB.md) for the frozen league set, timestamp requirements,
paired-market methodology and promotion gates. Market comparison is diagnostic-only unless
bookmaker capture and kickoff timestamps are verified as timezone-aware and pre-kickoff.

## Prospective 1X2 selection

**Матчи → Отбор 1X2** shows an experimental paper comparison. The first valid observation during the last 24 hours before kickoff freezes a decision even if it is a pass. The scanner and dashboard share the same SQLite journal and cannot reprice that decision. The trial runs when scans finish or the app receives prices while the dashboard is open. It does not place bets, authorize Value picks or replace the original forecast.

* Every decision uses the original verified prediction and a full price triplet from one named bookmaker. At least two distinct bookmakers must supply comparable lines. Prices must have been received within 30 minutes. Provider update times are checked when present.
* Only results settled before 00:00 UTC on the decision day are used to calibrate the draw probability and the conditional home win probability. Competition IDs separate leagues with identical names. Sparse league estimates shrink toward the global residual for similar matches.
* The candidate combines 40% calibrated probabilities with 60% median no-vig market probabilities. Selection requires at least 65%, agreement of the calibrated model and a majority of books with the consensus favourite, and a maximum spread of 12 percentage points. A drop of at least two percentage points supported by a majority of common bookmakers blocks selection. Movement uses an earlier observation outside the 24-hour window and at least ten minutes between receipts. Missing movement stays unknown.
* ROI uses one hypothetical unit per settled prediction and the exact saved price for each method's own outcome. The dashboard separates the prospective sample, the all-match baseline, and a read-only replay of earlier snapshots. The archive is exploratory. High hit rates alone do not establish profitability.

Run the chronological replay against a local SQLite database or a compressed backup, with a split by decision time.

```sh
python -m scripts.replay_consensus /path/to/backup.sqlite.gz --split 2026-12-22 --timezone Asia/Tashkent
```

## Runtime ledger diagnostics

The ledger stores the time each main, AI or market forecast was ready and the time SStats quotes were received when available. The live AI comparison uses forecasts with verified pre-match timing. Older, unverified records remain in the archive.

The main-model forecast ledger reports ten-bin reliability tables separately for P1, draw and P2, using only forecasts with a verified settled result. It also stores `xg_used` for new main-model forecasts and reports the share among rows where that flag was actually recorded. Legacy rows created before the flag existed remain untracked; their xG use is not inferred retrospectively. The independent LLM comparison reports paired per-fixture Brier/log-loss error correlations; this is a diversity diagnostic only, not an implemented weighted ensemble.

## Tests

```bash
python -m unittest discover -s tests -v
```

The Streamlit app entry point is `App.py`.

## Broad league coverage and fixture scanning

SStats is the primary schedule provider and the sole source of automatic bookmaker prices. ESPN, TheSportsDB and, when configured, football-data.org provide additional fixtures and visual metadata. Those fixtures can receive model forecasts, and their price fields are removed. SStats context endpoints enrich SStats fixtures by numeric game ID or Flashscore event ID. The scanner preserves the last successful result when no provider confirms the requested schedule. It converts kickoff to the app timezone before selecting the calendar window.

Historical engine training keeps the original priority leagues first and then includes every configured seasonal CSV division, plus English League One/Two and German 3. Liga codes. A configured division with no current CSV data is skipped naturally by the source; it no longer disappears merely because it was omitted from a hard-coded 15-league list.

The statistical engine now namespaces team form, Elo ratings, H2H, rest-day history and probability calibration by the exact competition division code. League goal-rate and xG baselines are also competition-specific. A sparse competition shrinks toward neutral priors rather than borrowing aggregate rates from other divisions. This prevents men's, women's, national-team, youth and separate competition datasets from silently calibrating or training one another; as a consequence, a competition with little historical data may produce fewer strong candidates until its own sample is sufficient. SStats and ESPN schedule adapters classify recognized senior internationals, age groups and women's competitions into separate division codes; any unrecognized competition receives a stable private code instead of the shared generic `G` bucket.

The engine cache fingerprint is bumped to v13.4.5 so deployments rebuild the model after removing unvalidated home/form multipliers and adding team-rate shrinkage. The scanner builds a cross-league **Best picks of the day** shortlist using available real bookmaker prices, minimum model edge and expected-value filters, and positive fractional Kelly. Automatic picks now require at least 5% Edge and 5% EV in addition to the configured minimum probability. The probability used for ranking and confidence labels is the final market-blended probability, not the raw model probability; its label is explicitly not a historical hit-rate estimate. Value uses a blend weighted 40% toward the model and 60% toward the no-vig market on complete lines. Model Lab reports how this exact blend compares with the model and the market on the same holdout fixtures. Model fair odds are never treated as bookmaker prices or used to create bets. Automatic portfolio additions are disabled by default. When explicitly enabled, only a complete named-bookmaker 1X2 line is eligible; full-time goals over/under 2.5 is additionally eligible only when at least 500 paired historical fixtures show lower Brier and log loss than the de-vigged bookmaker benchmark with both paired 95% confidence intervals below zero. BTTS, corners and cards remain forecast-only and are never auto-added. Other goal-total lines may appear as separately screened signals, but they are not automatically staked. If no priced candidate passes the filters, the shortlist reports no qualified value picks. The ranking is a decision aid, not a guarantee of profit.


## Manual odds and historical corners/cards

Automatic additions to the virtual portfolio are disabled by default. If explicitly enabled, only a complete same-bookmaker 1X2 line or a full-time goals 2.5 line that passes the separate bookmaker-benchmark gate can be considered. BTTS, corners and cards remain forecast-only. The feature only updates the virtual portfolio and never places a real bookmaker bet. A user can also enter a bookmaker's decimal price manually; estimated/fair odds are never prefilled as bookmaker prices.

Markets currently exposed in the manual selector include 1X2, goals over/under 2.5, BTTS yes/no, total corners over/under 8.5/9.5/10.5, and total cards over/under 3.5/4.5/5.5. Enter the bookmaker's decimal odds for the exact selected outcome (for example, if the selected market is goals over 2.5 and the bookmaker lists 1.85, enter `1.85`). Do not enter the model's fair odds or the stake amount. The UI shows model probability, raw implied probability, blended probability, edge and EV. Automatic scan-based portfolio additions are disabled by default. If explicitly enabled, 1X2 requires a complete named-bookmaker three-way line; goals over/under 2.5 can also be auto-added only when the startup walk-forward backtest finds at least 500 paired historical bookmaker-priced fixtures and the model beats the de-vigged market on both Brier score and log loss with paired 95% bootstrap confidence intervals entirely below zero. The scanner then needs a real totals price from SStats detailed bookmaker markets; missing or uncorroborated SStats prices remain blank. Manually entered per-card prices are kept separate from automatic scan quotes and are never merged into the SStats feed. The historical gate is a safeguard, not proof of future profitability. Otherwise totals stay forecast-only. BTTS, corners and cards remain view-only. Corner/card options are shown only where the historical feed contains at least 30 observed match rows for that league/market. The current binary EV model supports half-point lines only; integer and quarter lines can push or split a stake and are excluded from actionable value calculations until those settlement outcomes are modelled explicitly.

The new historical statistics baseline learns from football-data.co.uk columns `HC`, `AC`, `HY`, `AY` and recorded `HR`, `AR`, using league rates and same-venue team rates. It is trained from five chronological seasonal CSVs per configured league alongside the goals engine. Each scan logs a leakage-safe walk-forward MAE for corner/card totals where at least 30 earlier observations exist; the cache fingerprint was bumped to force retraining. Missing stats are not imputed as zero. Corner/card totals use a Negative-Binomial approximation when the historical counts are overdispersed and otherwise a Poisson approximation; this is an initial baseline, **not yet a validated or calibrated betting model**. Backtest it chronologically against an untouched holdout before treating probabilities as reliable. These markets must be settled using actual corner/card results, not the final goal score.


## Bookmaker benchmark and staking controls

The same chronological evaluator also reports goals over/under 2.5 binary Brier/log-loss and bootstrap intervals (`goals_over25`); the runtime market-promotion gate uses 1,000 paired bootstrap resamples and requires at least 500 paired fixtures. When historical CSVs contain paired `B365>2.5`/`B365<2.5`, `Avg>2.5`/`Avg<2.5`, or supported equivalent columns, it compares model forecasts and de-vigged market probabilities on identical fixtures (`goals_over25_candidate_minus_market`). This is an evaluation harness, not proof of an edge; actual seasonal data must be run before promoting automatic total bets.

The model.walk_forward.walk_forward_compare evaluator reports a 1X2 bookmaker benchmark when a complete odds triplet is present (B365, Pinnacle/PS, William Hill, average odds, or Betway column sets). It reports proportional, power and Shin de-vig estimates. Compare candidate_on_market_rows directly with market; both use identical fixtures. Metrics include Brier, log loss, accuracy, an explicitly labelled H/D/A-order RPS diagnostic, and bootstrap 95% intervals. RPS for 1X2 depends on the chosen class order because outcomes are not naturally ordinal; do not interpret it as a uniquely canonical metric. The walk-forward harness accumulates calibration targets only after forecasting each calendar date. Rows without complete historical odds are excluded from paired market comparisons.

The temporal half-life is configurable in walk_forward_compare(half_life_days=...). tune_half_life(rows) compares 60, 90, 120, 180, 270 and 365 days by chronological log loss, preferring paired market-covered rows where available. This is a tuning tool, not a final performance estimate: select on a development period and confirm once on a later untouched holdout.

Real/manual prices must pass the minimum probability, market-specific historical validation, minimum Edge, minimum EV, and positive Kelly. The production staking policy is fixed at **¼ Kelly**, with a hard maximum of **1% of bankroll per market**, **2% combined exposure per fixture** across correlated markets, and **5% cumulative stake turnover per calendar day**. The minimum executable decimal price is **1.70**; a lower price may remain visible as a forecast but cannot be staked. SQLite checks limits against the current open and same-day settled stakes and commits each position and its balance movement together. Manual portfolio additions require an explicit click. This is paper/virtual portfolio accounting only; the app does not place bookmaker bets. A single entered price's implied probability still contains bookmaker margin; the current 40% blend is a provisional setting, not an optimized coefficient. It must be tuned on a chronological out-of-fold dataset before making claims of model advantage.

API credentials entered through the sidebar are stored separately in the git-ignored `.neuro_secrets.json` file on the app host (owner-only permissions); they are not placed in portfolio JSON, Gist portfolio sync, or downloadable backups. This local file is not durable on Streamlit Community Cloud. For cloud deployments, configure credentials in **Manage app → Settings → Secrets**. API password inputs intentionally remain blank after a page reload; the app resolves configured values server-side and the API Center shows which source is active. See [DEPLOYMENT.md](DEPLOYMENT.md). .gitignore excludes local databases, credentials, and generated caches.

## Free SStats.net football odds source

The scanner uses SStats.net as its primary source with one personal API key configured in the sidebar or Streamlit Secrets. It requests upcoming games through `/Games/list` and reads the compact match-level 1X2 and totals prices included in the game response. For up to 300 fixtures per scan by default (SSTATS_DETAIL_MAX_PER_SCAN, zero disables details), it additionally requests `/Odds/{gameId}` to enrich the card with bookmaker-specific markets such as BTTS, totals, corners, cards, and handicap where supplied.

The key is sent only as the documented `apikey` query parameter. It is kept out of logs, portfolio data, and Gist synchronization; UI-entered keys are stored in the private local secrets file. The displayed receipt time describes when the app received the data. It does not imply the bookmaker updated its offer at that instant. A detailed card identifies the bookmaker for the selected outcome when the provider supplies that mapping. Compact match-list prices may not include bookmaker attribution. The same SStats key is also used for `Games/injuries`, `Ls/GameInfo`, and `Ls/GameLineups` where those endpoints return data. `Ls/List` resolves an event ID only to enrich an already-selected SStats fixture; it does not create a second schedule source.

The dashboard and scanner's **Текущие коэффициенты** panel share an account-specific, read-only price cache. While open, they request detailed prematch prices for unambiguous SStats game IDs in batches of up to 300 (SSTATS_BOARD_MAX, zero disables background requests). If the detailed feed has no named prices, the app also checks a unique linked event via Ls/GameOdds for a timestamped full-time 1X2 line. The app normally checks again after 22 minutes. Detail requests are spaced at least 0.4 seconds apart. A 401, 403 or 429 pauses the worker for 30 minutes. **Все линии** includes prices for alternative lines and fixtures without a model forecast. Only exact full-match selections with a named bookmaker and valid receipt within 30 minutes are shown as current. A refresh does not reprice a saved recommendation or portfolio entry.

Official documentation: https://api.sstats.net/docs/

## TOP MATCHES · Independent AI Deep Analysis

After the standard scanner completes, the app builds a separate shortlist of up to seven fixtures for independent AI review. Selection is based on at least ten completed home matches for the home team and ten away matches for the away team, then ranks candidates by available venue-specific history, xG/xGA coverage, and historical corners/cards coverage. It does **not** require a 65% favourite from the primary model, a complete SStats odds line, or any bookmaker quote. Missing SStats context is reported as missing evidence; it does not silently disable historical analysis.

The selected provider receives one compact batch request. Groq remains available through its own API key. **Grok (xAI) is a separate provider** and uses model `grok-4.7` with `XAI_API_KEY`; this key is stored separately from `LLM_API_KEY`. For compatibility, an existing Grok key previously entered in the generic LLM field can still be used until a dedicated xAI key is provided. The current provider key is selected automatically from the configured provider.

Each dossier contains venue-specific completed-goal history, provider xG/xGA history, locally modelled aggregate-shot proxy xG/xGA in separate fields, and observed corners/cards history with sample counts. xG observations are filtered to dates strictly before the fixture's calendar day. The primary model's probabilities, selected pick, bookmaker prices, EV, Edge, and Kelly are not sent to the independent analyst.

The independent response includes a separate 1X2 probability distribution, expected goals and goal totals/BTTS, expected corners and corner totals, expected cards and card totals, plus evidence-bounded commentary on lineups, injuries, referee, form, and risks. Markets without sufficient supporting history are returned as `null`, not fabricated. Probabilities are validated, totals must be monotone as lines increase, and only the validated 1X2 distribution is written to the existing independent forecast ledger.

The main scan and the manual **Refresh SStats dossier and repeat AI analysis** action both use the selected provider's key. SStats refresh is optional for the manual action: when it is unavailable, the analysis still runs on the verified historical dossier already available. Provider errors and rate limits are written to the scan diagnostic log. The independent AI cannot approve a bet, change the primary forecast, or override any Strong/Value/portfolio safeguard.

The Statistics tab's **AI versus model** view compares the two probability distributions on exactly the same settled fixtures. It reports accuracy, multiclass Brier score, log loss, and paired prediction history with each system's pick/probabilities. Forecasts are recorded before kickoff and are reconciled only against confirmed final results. These metrics are forecast-quality measures, not betting ROI; a small sample is not enough to establish which forecaster is better.

## Algorithm integrity update 13.12.0

The production trainer now prepares only historical fixtures with a valid date, non-empty team identities, and finite non-negative integer final scores. Missing scores are never replaced with 0-0. All configured leagues are merged into one global chronological stream; every fixture on a calendar date is forecast before any result from that date is ingested. This prevents same-day results from leaking into later same-day forecasts and calibration updates. The training log reports excluded rows by reason.

The historical validation cache is fingerprinted by the application/model version as well as the exact input rows and matrix size. A model-version change therefore forces a fresh walk-forward calculation instead of reusing a report produced by an earlier algorithm.

The scanner separates **model forecasts** from **actionable Value**:
- 1X2 is eligible for Value only after at least 500 paired historical fixtures show lower Brier score and log loss than a complete de-vig bookmaker 1X2 line, with both paired 95% bootstrap intervals below zero. The live quote must also be a complete line attributed to one named bookmaker.
- Full-time goals over/under 2.5 has the same paired bookmaker-benchmark requirement and also retains its exact-line chronological check and same-bookmaker live-price requirements.
- Other goals lines, BTTS, corners and cards remain forecast-only until their own exact-market, paired bookmaker benchmark is implemented and passes out-of-sample checks. A comparison against the league average alone is not evidence of bookmaker value.
- A market may still appear as a high-ranked model forecast without being approved as a bet. Forecast probability, Value status, and portfolio eligibility are separate concepts.

The 1X2 market benchmark uses its own paired bootstrap resampling budget so the bookmaker promotion gate can be calculated without paying for unnecessary bootstrap intervals on every diagnostic metric. The validation cache is versioned to invalidate reports from older model logic.

These controls are deliberately conservative: a market may show no Value picks until sufficient independent historical evidence and attributable bookmaker prices are available. Do not lower these gates merely to increase the number of displayed bets.

## Balanced forecast profile and strong-forecast threshold

The default scanner ordering is now **balanced** rather than probability-only or EV-only. In the combined shortlist, the display score weights model confidence at 55%, expected value at 20%, no-vig edge at 15%, and fractional Kelly at 10%. In the market-specific tabs, an already-approved Value recommendation is ranked with 60% event probability, 25% executable EV, and 15% no-vig edge. These are display-order weights only; they do not change eligibility.

A dedicated `STRONG_FORECAST_MIN_PROB = 0.65` setting labels a market forecast as **strong** when its own selected event probability is at least 65% (inclusive). Forecasts below 65% remain visible in the full forecast view but are clearly labelled as below the strong threshold. The setting is shared with the existing 65% virtual-portfolio probability floor; it does not replace the user-adjustable minimum probability for Value candidates.

Important separation:
- EV and edge affect balanced ordering only when the fixture already has a recommendation from the strict Value selector. That means the exact market passed its out-of-sample bookmaker benchmark, a complete line from one named bookmaker, the minimum Edge and EV, and positive Kelly.
- Forecasts without a validated Value recommendation are ranked by their own event probability. Unverified or incomplete odds cannot improve their rank.
- The Value gates, bookmaker benchmarks, Edge/EV floors, 2% Kelly stake cap and settlement rules have not been relaxed.
- The 65% label is not a claim of 65% historical accuracy and is not a guarantee. Actual calibration and profitability must still be measured from immutable pre-match forecasts and settled outcomes.

The scanner's manual 1X2 view also now requires a complete P1/X/P2 line attributed to the same named bookmaker before it labels the market line coherent.

## One-click dashboard strong-event shortlist

A completed scan returns the user to the main dashboard automatically. The dashboard's **Strong events · all verified markets** section consolidates actionable recommendations across the market families that have actually passed their own historical bookmaker validation.

A dashboard row is shown only when all of the following are true:
- A real SStats quote is recorded for the exact selected outcome; estimated/fair odds are never substituted.
- Decimal odds are at least 1.70.
- The final market-blended probability is at least 65%.
- The already validated recommendation passed at least 5% no-vig Edge, 5% executable EV, positive Kelly, and the selector's exact coherent same-bookmaker line checks.
- The fixture passed the Strong/Value context gate and both teams have at least ten venue-specific historical matches.

The scanner persists per-selection odds-source provenance so the dashboard can reject model-only or unknown prices. The current historical benchmark deliberately limits actionable Value to 1X2 and full-time O/U 2.5 where the independent out-of-sample gates pass. BTTS, corners and cards remain visible as forecasts but are not promoted to Value until their own paired bookmaker benchmarks pass. If no fixture satisfies every requirement, the dashboard reports an empty qualified shortlist rather than lowering thresholds or fabricating candidates.

This is a conservative operational shortlist, not a promise that each event will win or that a fixed daily number of bets will exist. The 65% figure is a model probability after the market blend, not a measured hit rate. Monitor realized Brier, log loss, calibration, closing-line value and paper-portfolio ROI before considering any change to the filters.



## Result settlement source order

Score settlement checks ESPN first, then queries football-data.org by fixture ID only when that ID is explicitly tagged as football-data.org, and finally uses date/team matching through football-data.org and OpenLigaDB. The token used by the UI is passed into date-based lookup explicitly rather than relying on a separate Streamlit session-state key. SStats fixture IDs are preserved as SStats provenance and are not mistaken for football-data.org IDs. SStats continues to settle corner/card markets through its verified full-time statistics parser; goal-score settlement is not inferred from undocumented fields.

### Проверка цены в «Матчи → Отбор 1X2»

После запуска приложения фоновый поток проверяет SQLite каждые 45 секунд. Нужен настроенный серверный ключ SStats. Временный ввод ключа в браузере не запускает общий сбор. При закрытии вкладки поток работает до остановки процесса. Спящий сервер пропустит окна сбора. Сразу после запуска время последнего цикла видно в разделе отбора.

Для отобранных матчей с точным ID SStats и совпадающим временем начала запрашивается цена исходного букмекера в течение пяти минут после отметок −60, −30, −15 и −5. До пяти запросов за цикл. При HTTP 401, 403 или 429 сбор приостанавливается на 30 минут. Таблица `trial_prices` хранит наблюдения отдельно от замороженных решений. Время получения и отметка поставщика должны быть позже записи решения. В последнем окне данные поставщика могут быть обновлены максимум за десять минут до начала.

CLV считается после старта по формуле «вход / последняя подтверждённая цена за последние пять минут − 1». Учитываются также более свежие датированные снимки обычного скана. Пропуски не равны нулю. Это последняя доступная котировка, официальная цена закрытия может отличаться. Среднее CLV сопровождается размером выборки. ROI считается только по подтверждённым результатам. После четырёх часов без FT матч попадает в предупреждение и остаётся в списке ожидающих. Сравнение подгруппы с положительным ожиданием носит исследовательский характер и не меняет правила отбора, Value или портфель.

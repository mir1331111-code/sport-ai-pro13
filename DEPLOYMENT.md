# Deploy NEURO BET PRO

The app entry point is `App.py`. It is a Streamlit application and the repository includes its runtime dependencies in `requirements.txt`.

## Streamlit Community Cloud
## Match and odds source priority

SStats is the primary match feed and the only automatic source of bookmaker quotes. ESPN, TheSportsDB and configured football-data.org can add fixtures missing from SStats and supplement visual metadata. Supplemental fixtures carry no bookmaker prices. SStats fixture IDs are retained for `Odds/{gameId}` and context endpoints.

SStats also supplies optional match context through its own Games/injuries, Ls/GameInfo and Ls/GameLineups endpoints. Ls/List only resolves the SStats/Flashscore event ID for a fixture already selected by Games/list; it never adds or replaces scanner fixtures.

A routine scan reuses the fitted model and refreshes the current fixture feeds. An expired SStats history cache or a new competition leaves matches with limited training coverage in the forecast view. Use the scanner's **Обновить историю команд текущих лиг** button to request a history update, or **Полное обновление архивов + market benchmark** to rerun the market checks. A fresh container without a fitted cache builds the base model from seasonal CSVs and the saved SQLite archive.

1. Open [share.streamlit.io](https://share.streamlit.io/) and switch to the GitHub workspace for mir1331111-code.
2. Manage the app connected to `mir1331111-code/sport-ai-pro13`, branch `main`, entry point `App.py`.
3. Before adding credentials or portfolio data, open **Manage app → Settings → Sharing** and select **Only specific people can view this app**. The GitHub repository is public, so a Streamlit app deployed from it is public by default unless its Sharing setting is explicitly changed. The dashboard is visible to all viewers. Administrative controls require a separate password. Set SPORTAI_ADMIN_PASSWORD at the top level of Secrets to a unique random password of 24 or more characters. Missing passwords and passwords shorter than 16 characters disable administration. Sign out after use. The session expires after eight hours on the next full page run. Keep Sharing private even when login is enabled.
4. Open **Manage app → Settings → Secrets** and add the persistent secrets you actually use. Example:

   ```toml
   GITHUB_TOKEN = "your_fine_grained_github_token"
   SSTATS_API_KEY = "your_sstats_key"
   LLM_API_KEY = "your_groq_key"
   APP_TIMEZONE = "Asia/Yekaterinburg"
   # Optional:
   FDORG_TOKEN = "..."
   FOOTBALLAPI_KEY = "..."
   XAI_API_KEY = "..."
   ```

   Replace `APP_TIMEZONE` with your own IANA timezone (for example `Europe/Helsinki` or `Asia/Yekaterinburg`). `GITHUB_TOKEN` is a fine-grained GitHub token with **Gists: Read and write** only; it is used for the encrypted SQLite Secret Gist backup. Do not paste secrets into repository files or send them in chat.
5. Save Secrets, then open the app and confirm the API Center reports `Streamlit Secrets` for configured keys and `GITHUB_TOKEN` as configured. Password fields intentionally remain blank after page reload; blank does not mean the server-side key is missing.
6. Use **🔎 Проверить подключение SStats.net** and **🔎 Проверить AI-подключение** to verify the configured providers. The same SStats key is used for fixture, odds and supported context endpoints; a separate API-Football key is optional.

   Sidebar-entered credentials are saved separately in the git-ignored `.neuro_secrets.json` file with owner-only permissions. This is a convenience for local/private persistent hosts, not durable cloud storage: Community Cloud may clear local files on reboot or redeploy. Prefer Streamlit Secrets for every cloud deployment.

### Durable forecast and learning history

All pre-match main-model forecasts, independent AI forecasts, market recommendations,
verified results and calibration decisions are stored in the same SQLite file
(`DB_FILE`). The scanner attempts an encrypted backup after each scan, and the
application checks for changed SQLite data periodically while it remains open.
On a fresh container, the encrypted remote database is restored only if the local
database is empty. Existing local rows are never silently overwritten.

To protect the history across Streamlit Community Cloud restarts and redeploys,
the app now needs only **one Streamlit Secret**. Create a fine-grained personal
access token in GitHub and grant the account permission **Gists: Read and write**
(no repository access is needed). Then open **Manage app → Settings → Secrets**
and add:

```toml
GITHUB_TOKEN = "paste_your_fine_grained_token_here"
```

The application automatically discovers its existing managed Secret Gist or
creates one on the first successful backup. You do not need to create a Gist or
configure `GIST_ID` / `NEURO_BACKUP_KEY` manually. The SQLite snapshot is
encrypted before upload; the encryption key is derived from this token, so the
same token is required to decrypt previous backups. **Keep the token in a
password manager and do not rotate or revoke it unless you have first migrated
the existing backup with the same encryption key.** Anyone who obtains the
Secret Gist URL can view its files, but the database contents remain encrypted.
Never publish the Gist URL or put the token in the repository.

Existing installations with all three legacy secrets (`GIST_ID`,
`GITHUB_TOKEN`, `NEURO_BACKUP_KEY`) remain supported. Keep their original
values unchanged to retain access to the old backup. Without a valid
`GITHUB_TOKEN`, statistics still accumulate in the current local SQLite file,
but Streamlit Cloud may erase them when its container is replaced.

The online learner uses only earlier settled **main-model** forecasts. It records
shadow probabilities first; future probability corrections are applied only
after at least 200 eligible shadow decisions improve both Brier and Log Loss by
at least 1%. It does not rewrite Poisson/Elo weights, Value gates or staking rules.

5. Run the scanner. It uses the SStats numeric game ID for Games/injuries and resolves the Flashscore string event ID for Ls/GameInfo and Ls/GameLineups. The Ls/List request uses Upcoming/Limit filters, matches by ordered teams and exact source/app-local/UTC date candidates, and never sends numeric SStats IDs to the Flashscore detail endpoints.

Streamlit Community Cloud reads `requirements.txt` and installs the Python dependencies. Dependency changes trigger a full redeploy. The app disables Streamlit's source-file watcher because a hot reload can unload a module while another session is importing it. If the app still shows an older build after a push, restart it from **Manage app → Reboot app** so the new code loads in a fresh process. The active build ID is displayed in the sidebar.

## SStats context request limits

The scanner checks injuries for up to 20 upcoming SStats fixtures within 24 hours and checks lineups for up to 12 fixtures within six hours of kickoff. Responses are cached. Provider coverage varies by competition. An empty injuries response is only a successful feed response for that fixture; it is not proof that every player is available. A starting XI is confirmed only when the response can be mapped to exactly 11 players for both teams. Missing or ambiguous data stays unknown and Strong/Value remains blocked.

## Other optional data-source secrets

Existing app integrations can be configured in Streamlit Secrets as needed:

```toml
FOOTBALLAPI_KEY = "..."
FDORG_TOKEN = "..."
SSTATS_API_KEY = "..."
```

These are optional for launching the application; the specific features they supply will remain unavailable until configured.

## Local run

From the repository root:

```bash
python -m pip install -r requirements.txt
streamlit run App.py
```

## First-run checklist

1. Confirm the app opens and the scanner can load fixtures.
2. Paste the SStats key into the left sidebar and run **🔎 Проверить подключение SStats.net**.
3. Run a scan. The log reports SStats event-ID matches, injury checks, confirmed XIs and confirmed referees. Markets without verified historical coverage remain forecast-only.
4. In the scanner, optionally upload the historical match CSV for women's competitions/national teams and the separate pre-kickoff context CSV. Their accepted schemas and leakage checks are enforced by [`data/history_import.py`](data/history_import.py) and [`data/context_history.py`](data/context_history.py).
5. Run the walk-forward Base vs Context ablation. Context is promoted only when at least 500 paired out-of-time matches show improvement in both Brier score and Log Loss.

A successful deployment does not mean the new context model has already demonstrated a higher hit rate or positive return. Until real historical context data passes the stated tests, Context probabilities remain equal to Base; corners, cards and Asian handicaps remain informational and are not automatically staked.


## Security and access-control requirements

**This application is single-tenant and does not implement user authentication or
per-user data isolation.** The SQLite database and local portfolio JSON are shared
by the running deployment. Streamlit session state is not a substitute for
authorization around those shared files.

Do not expose a deployment containing real API credentials, portfolio history,
or bank data as a public app. Restrict it to a private audience, or place it behind
an identity-aware access proxy that authenticates every request before it reaches
Streamlit. Do not rely on a password-type input as access control.

API-key inputs are intentionally blank on page load. Existing keys are resolved
inside the server process from Streamlit Secrets, environment variables, or the
local owner-only secret file. Leave the input empty to keep using that server-side
key; type a new value only to replace it. A password field masks typed text visually,
but its initial value must never be populated with a server-side secret.

## Automatic scans

The server launches a three-calendar-day scan every six hours from the start of the last successful scan (including manual scans). A live process checks the SQLite ledger every minute. Missed intervals coalesce into one run on wake-up. On failure the previous published cards stay available and the worker retries after 30 minutes. Manual and scheduled scans share a lock. Automatic runs do not place virtual bets or call LLM providers. They use server credentials and consume provider quotas, including SStats. The sidebar shows the next attempt in the application timezone.

Auto mode starts when a server SStats key or a prior scan is available. Set the top-level Streamlit secret `SPORTAI_AUTO_SCAN = "off"` to disable it, or `SPORTAI_AUTO_SCAN = "on"` to run even on a fresh installation with public schedule sources only. For uninterrupted operation use an always-on single application process. Streamlit Community Cloud can suspend inactive apps. During suspension no background thread can run.

The “База 65%+” dashboard filter uses the first timestamped base forecast for the exact kickoff. Current prices can change. This confidence subset has its own coverage and is independent of the prospective consensus experiment and portfolio.

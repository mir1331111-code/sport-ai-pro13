"""model/engine.py — Poisson + Dixon-Coles + Elo + H2H + calibration."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict

from data.team_names import normalize_team
from model.calibration import PlattCalibrator
from model.temporal import _as_date, days_since_last_match, estimate_dixon_coles_rho, weighted_mean


def _new_team():
    return {
        "hs": [],
        "hc": [],
        "as": [],
        "ac": [],
        "form": [],
        "hs_dates": [],
        "hc_dates": [],
        "as_dates": [],
        "ac_dates": [],
        "hs_xg": [],
        "hs_xga": [],
        "as_xg": [],
        "as_xga": [],
        "hs_xg_dates": [],
        "hs_xga_dates": [],
        "as_xg_dates": [],
        "as_xga_dates": [],
        "hs_pxg": [], "hs_pxga": [], "as_pxg": [], "as_pxga": [],
        "hs_pxg_dates": [], "hs_pxga_dates": [],
        "as_pxg_dates": [], "as_pxga_dates": [],
    }


def _number(value):
    try:
        result = float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and 0.0 <= result <= 8.0 else None


def _row_xg_pair(row):
    """Extract home/away expected goals from common historical-feed schemas."""
    if not isinstance(row, dict):
        return None, None

    def first(*keys):
        for key in keys:
            value = _number(row.get(key))
            if value is not None:
                return value
        return None

    home_xg = first("HxG", "home_xg", "homeXG", "xG_home", "xg_home",
                    "HomeXG", "home_expected_goals")
    away_xg = first("AxG", "away_xg", "awayXG", "xG_away", "xg_away",
                    "AwayXG", "away_expected_goals")
    # Some feeds expose the same match pair as xG (home) and xGA (away).
    if home_xg is None or away_xg is None:
        fallback_home = first("xG", "xg")
        fallback_away = first("xGA", "xga")
        if home_xg is None:
            home_xg = fallback_home
        if away_xg is None:
            away_xg = fallback_away
    if home_xg is None or away_xg is None:
        return None, None
    return home_xg, away_xg


def _new_lp():
    return {
        "rho": -0.13,
        "w_dc": 0.72,
    }


def is_cup(div: str) -> bool:
    return div in ("C1", "EL", "EC")


def _norm(name: str) -> str:
    """Normalize club suffixes without deleting meaningful name words."""
    if not name:
        return ""

    s = unicodedata.normalize("NFKD", str(name).casefold())
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).strip()
    # Club designators are only removable at the end. Words such as City,
    # United and County are part of many real club names and must be retained.
    s = re.sub(r"(?:\s+(?:football club|fc|afc|cf|sc|ac))+$", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


def _division_key(value) -> str:
    """Normalize a competition code used to isolate learned model state."""
    return str(value or "G").strip().upper() or "G"


def _canonical_team_name(team) -> str:
    """Resolve conservative provider aliases before reading/writing team state."""
    raw = str(team or "").strip()
    if not raw:
        return ""
    return normalize_team(raw) or raw


def _team_state_key(division, team):
    """Keep normalized team form/Elo/H2H/rest history inside one competition."""
    code = _division_key(division)
    name = _canonical_team_name(team)
    return name if code == "G" else (code, name)


def _h2h_state_key(division, home, away):
    """Preserve the legacy raw-name key used by existing H2H consumers."""
    code = _division_key(division)
    home_name = str(home or "").strip()
    away_name = str(away or "").strip()
    return (
        (home_name, away_name)
        if code == "G"
        else (code, home_name, away_name)
    )


def _canonical_h2h_state_key(division, home, away):
    """Alias-safe H2H index, separate from the backwards-compatible public map."""
    code = _division_key(division)
    home_name = _canonical_team_name(home)
    away_name = _canonical_team_name(away)
    return (
        (home_name, away_name)
        if code == "G"
        else (code, home_name, away_name)
    )


class Engine:
    def __init__(
        self, matrix_n: int = 12, *, temporal_weighting: bool = True,
        league_rho_fitting: bool = True, form_adjustment_weight: float = 0.0,
    ):
        self.matrix_n = int(matrix_n)
        self.temporal_weighting = bool(temporal_weighting)
        self.league_rho_fitting = bool(league_rho_fitting)
        # Disabled in production by default. Walk-forward research arms may
        # opt in to test whether recent points add information beyond goal rates.
        self.form_adjustment_weight = max(
            0.0, min(0.5, float(form_adjustment_weight))
        )

        self.elo: dict = {}
        self.st = defaultdict(_new_team)

        self.hg: list = []
        self.ag: list = []
        self.hg_dates: list = []
        self.ag_dates: list = []

        self.lg_hg = defaultdict(list)
        self.lg_ag = defaultdict(list)
        self.lg_hg_dates = defaultdict(list)
        self.lg_ag_dates = defaultdict(list)
        self.league_scores = defaultdict(list)

        # xG-хранилища лиг (инициализация перенесена из ленивого hasattr в add())
        self.lg_hxg = defaultdict(list)
        self.lg_axg = defaultdict(list)
        self.lg_hxg_dates = defaultdict(list)
        self.lg_axg_dates = defaultdict(list)

        # Modelled aggregate-shot xG is never mixed into provider xG.
        self.lg_phxg = defaultdict(list)
        self.lg_paxg = defaultdict(list)
        self.lg_phxg_dates = defaultdict(list)
        self.lg_paxg_dates = defaultdict(list)

        # Параметры, доступные для A/B через forecast ledger
        self.half_life_days = 180.0
        self.rest_days_adjustment = True

        # Кэш оценки rho: пересчёт только когда история реально изменилась
        self._rho_cache = {}

        # H2H хранится в перспективе команды, указанной первой.
        #
        # Например:
        # A 2:1 B
        #
        # h2h[(A, B)] -> [+1]
        # h2h[(B, A)] -> [-1]
        #
        # Поэтому матч учитывается независимо от того,
        # кто в будущем будет хозяином.
        self.h2h = defaultdict(list)
        # Canonical alias index is separate so legacy consumers can keep using
        # the original raw-name self.h2h keys without losing alias-aware lookup.
        self.h2h_aliases = defaultdict(list)

        # Calibration observations and transforms are isolated by competition.
        self.calib_logits = defaultdict(list)
        self.calib_outcomes = defaultdict(list)
        self.calibration_counts = defaultdict(int)
        self.calibrators = defaultdict(PlattCalibrator)
        self.calibrator = self.calibrators["G"]  # legacy default-division alias

        self.lp = defaultdict(_new_lp)

        self.match_count = 0
        self.last_match_date: dict = {}

        self.trained_n = 0

    def known_teams(self) -> set:
        out = set()

        for state_key in self.st.keys():
            team = state_key[1] if isinstance(state_key, tuple) and len(state_key) == 2 else state_key
            n = _norm(team)
            if n:
                out.add(n)

        return out

    @staticmethod
    def _logit(p: float) -> float:
        p = min(max(p, 1e-6), 1 - 1e-6)
        return math.log(p / (1 - p))

    def _m(self, values, default=1.0, dates=None, as_of=None):
        if not values:
            return float(default)
        if not self.temporal_weighting:
            return sum(values) / len(values)
        return weighted_mean(
            values, dates, as_of,
            default=default,
            half_life_days=self.half_life_days,
        )

    def _league_goal_rates(self, league, match_date):
        home = self.lg_hg.get(league, [])
        away = self.lg_ag.get(league, [])
        home_weight = min(1.0, len(home) / 20.0)
        away_weight = min(1.0, len(away) / 20.0)
        home_rate = self._m(home, 1.5, self.lg_hg_dates.get(league, []), match_date)
        away_rate = self._m(away, 1.2, self.lg_ag_dates.get(league, []), match_date)
        return (
            max(0.05, 1.5 * (1.0 - home_weight) + home_rate * home_weight),
            max(0.05, 1.2 * (1.0 - away_weight) + away_rate * away_weight),
        )

    def _p(self, lam, k):
        try:
            return (
                math.exp(-lam)
                * lam ** k
                / math.factorial(k)
            )
        except Exception:
            return 0.0

    def _form(self, team: str) -> float:
        form = self.st[team]["form"][-5:]

        if not form:
            return 0.5

        return sum(form) / (len(form) * 3)

    def form_str(self, team: str, lg: str = "G") -> str:
        out = ""
        team_key = _team_state_key(lg, team)

        for value in self.st[team_key]["form"][-5:]:
            out += {
                "3": "В",
                "1": "Н",
                "0": "П",
            }[str(int(value))]

        return out or "—"

    def calibrate(self, p: float, ci: int = 0, lg: str = "G") -> float:
        division = _division_key(lg)
        return self.calibrators[division].calibrate(p, ci)

    def refit_calibrator(self, lg: str = "G") -> None:
        """Fit one competition-specific calibration transform on past fixtures."""
        division = _division_key(lg)
        logits = self.calib_logits[division]
        outcomes = self.calib_outcomes[division]
        if len(logits) < 240 or len(logits) != len(outcomes):
            return
        self.calibrators[division].fit(logits[-6000:], outcomes[-6000:])

    def record_calibration(self, lg: str, prediction: dict, outcome: str | int) -> None:
        """Append one settled training label to its own competition calibrator."""
        division = _division_key(lg)
        outcome_code = (
            {"H": 0, "D": 1, "A": 2}.get(str(outcome).upper())
            if isinstance(outcome, str) else int(outcome)
        )
        if outcome_code not in (0, 1, 2):
            raise ValueError("outcome must be H/D/A or 0/1/2")
        raw = (prediction.get("p1_raw"), prediction.get("x_raw"), prediction.get("p2_raw"))
        if any(value is None or not math.isfinite(float(value)) for value in raw):
            raise ValueError("prediction must contain finite raw 1X2 probabilities")
        self.calib_logits[division].extend(self._logit(float(value)) for value in raw)
        self.calib_outcomes[division].extend(
            1.0 if outcome_code == cls else 0.0 for cls in range(3)
        )
        if len(self.calib_logits[division]) > 12000:
            del self.calib_logits[division][:-12000]
            del self.calib_outcomes[division][:-12000]
        self.calibration_counts[division] += 1
        if self.calibration_counts[division] % 150 == 0:
            self.refit_calibrator(division)

    def _p1px(
        self,
        lh: float,
        la: float,
        rho: float,
    ):
        N = self.matrix_n

        # A Poisson marginal depends only on its own lambda and goal count.
        # Compute each marginal once, not once for every cell in the score matrix.
        home_probs = [self._p(lh, goals) for goals in range(N)]
        away_probs = [self._p(la, goals) for goals in range(N)]
        matrix = [
            [home_probability * away_probability for away_probability in away_probs]
            for home_probability in home_probs
        ]

        # Dixon-Coles low-score correction (standard rho convention).
        # Apply only the four affected cells directly; avoid a dictionary lookup
        # for every cell in the N x N score matrix.
        if N:
            matrix[0][0] *= 1 - lh * la * rho
        if N > 1:
            matrix[1][0] *= 1 + la * rho
            matrix[0][1] *= 1 + lh * rho
            matrix[1][1] *= 1 - rho

        total = sum(map(sum, matrix)) or 1.0

        matrix = [
            [value / total for value in row]
            for row in matrix
        ]

        p1 = sum(
            matrix[i][j]
            for i in range(N)
            for j in range(N)
            if i > j
        )

        px = sum(
            matrix[i][i]
            for i in range(N)
        )

        return p1, px, matrix

    def add(
        self,
        h,
        a,
        hg,
        ag,
        row=None,
        match_num=None,
        total=None,
        match_date=None,
    ):
        """
        Добавляет уже сыгранный матч в состояние модели.

        Важно:
        этот метод вызывается ПОСЛЕ prediction в walk-forward.
        """

        div = _division_key(row.get("Div") if isinstance(row, dict) else "G")
        home_key = _team_state_key(div, h)
        away_key = _team_state_key(div, a)

        # Elo's learning-rate schedule advances only with this competition's
        # own history. A large men's league must not reduce the learning rate
        # for a smaller women's league, cup or national-team dataset.
        competition_samples = len(self.lg_hg.get(div, []))
        k = 48.0 - 32.0 * min(1.0, competition_samples / 1000.0)

        rh = self.elo.get(home_key, 1500)
        ra = self.elo.get(away_key, 1500)

        expected_home = 1 / (
            1
            + 10 ** (
                (ra - (rh + 60)) / 400
            )
        )

        score_home = (
            1.0
            if hg > ag
            else (0.5 if hg == ag else 0.0)
        )

        self.elo[home_key] = rh + k * (
            score_home - expected_home
        )

        self.elo[away_key] = ra + k * (
            (1 - score_home)
            - (1 - expected_home)
        )

        teams = self.st

        teams[home_key]["hs"].append(hg)
        teams[home_key]["hc"].append(ag)

        teams[away_key]["as"].append(ag)
        teams[away_key]["ac"].append(hg)

        stamp = match_date.isoformat() if hasattr(match_date, "isoformat") else match_date
        teams[home_key]["hs_dates"].append(stamp)
        teams[home_key]["hc_dates"].append(stamp)
        teams[away_key]["as_dates"].append(stamp)
        teams[away_key]["ac_dates"].append(stamp)

        home_xg, away_xg = _row_xg_pair(row)
        row_source = str((row or {}).get("xg_source") or "").casefold() if isinstance(row, dict) else ""
        row_kind = str((row or {}).get("xg_kind") or "").casefold() if isinstance(row, dict) else ""
        is_modelled_xg = row_kind == "modelled_proxy" or "shot_model" in row_source
        if home_xg is not None and away_xg is not None and is_modelled_xg:
            teams[home_key]["hs_pxg"].append(home_xg)
            teams[home_key]["hs_pxga"].append(away_xg)
            teams[home_key]["hs_pxg_dates"].append(stamp)
            teams[home_key]["hs_pxga_dates"].append(stamp)
            teams[away_key]["as_pxg"].append(away_xg)
            teams[away_key]["as_pxga"].append(home_xg)
            teams[away_key]["as_pxg_dates"].append(stamp)
            teams[away_key]["as_pxga_dates"].append(stamp)
        elif home_xg is not None and away_xg is not None:
            teams[home_key]["hs_xg"].append(home_xg)
            teams[home_key]["hs_xga"].append(away_xg)
            teams[home_key]["hs_xg_dates"].append(stamp)
            teams[home_key]["hs_xga_dates"].append(stamp)
            teams[away_key]["as_xg"].append(away_xg)
            teams[away_key]["as_xga"].append(home_xg)
            teams[away_key]["as_xg_dates"].append(stamp)
            teams[away_key]["as_xga_dates"].append(stamp)

        teams[home_key]["form"].append(
            3 if hg > ag
            else (1 if hg == ag else 0)
        )

        teams[away_key]["form"].append(
            3 if ag > hg
            else (1 if hg == ag else 0)
        )

        self.hg.append(hg)
        self.ag.append(ag)
        self.hg_dates.append(stamp)
        self.ag_dates.append(stamp)

        self.lg_hg[div].append(hg)
        self.lg_ag[div].append(ag)
        self.lg_hg_dates[div].append(stamp)
        self.lg_ag_dates[div].append(stamp)
        if home_xg is not None and away_xg is not None and is_modelled_xg:
            self.lg_phxg[div].append(home_xg)
            self.lg_paxg[div].append(away_xg)
            self.lg_phxg_dates[div].append(stamp)
            self.lg_paxg_dates[div].append(stamp)
            self.lg_phxg[div] = self.lg_phxg[div][-500:]
            self.lg_paxg[div] = self.lg_paxg[div][-500:]
            self.lg_phxg_dates[div] = self.lg_phxg_dates[div][-500:]
            self.lg_paxg_dates[div] = self.lg_paxg_dates[div][-500:]
        elif home_xg is not None and away_xg is not None:
            self.lg_hxg[div].append(home_xg)
            self.lg_axg[div].append(away_xg)
            self.lg_hxg_dates[div].append(stamp)
            self.lg_axg_dates[div].append(stamp)
            self.lg_hxg[div] = self.lg_hxg[div][-500:]
            self.lg_axg[div] = self.lg_axg[div][-500:]
            self.lg_hxg_dates[div] = self.lg_hxg_dates[div][-500:]
            self.lg_axg_dates[div] = self.lg_axg_dates[div][-500:]
        self.league_scores[div].append((stamp, hg, ag))
        self.league_scores[div] = self.league_scores[div][-500:]

        # ---------------------------------------------------------
        # H2H
        # ---------------------------------------------------------
        #
        # Старая реализация записывала только:
        #
        #   h2h[(home, away)]
        #
        # Поэтому при следующей встрече тех же команд с поменявшимися
        # местами хозяевами история фактически терялась.
        #
        # Теперь сохраняем обе перспективы:
        #
        # A 2:1 B
        #
        # A -> B = +1
        # B -> A = -1
        #
        # Это позволяет h2h_adjust() корректно работать независимо
        # от того, кто играет дома.

        diff = hg - ag

        home_h2h_key = _h2h_state_key(div, h, a)
        away_h2h_key = _h2h_state_key(div, a, h)
        self.h2h[home_h2h_key].append(diff)
        self.h2h[home_h2h_key] = self.h2h[home_h2h_key][-8:]

        self.h2h[away_h2h_key].append(-diff)
        self.h2h[away_h2h_key] = self.h2h[away_h2h_key][-8:]

        # The alias index joins historical H2H rows whose providers use a
        # different exact spelling for the same club. The public raw-name map
        # above remains backward-compatible for existing dashboards/tests.
        alias_home_key = _canonical_h2h_state_key(div, h, a)
        alias_away_key = _canonical_h2h_state_key(div, a, h)
        self.h2h_aliases[alias_home_key].append(diff)
        self.h2h_aliases[alias_home_key] = self.h2h_aliases[alias_home_key][-8:]
        self.h2h_aliases[alias_away_key].append(-diff)
        self.h2h_aliases[alias_away_key] = self.h2h_aliases[alias_away_key][-8:]

        # Ограничиваем историю команды.
        for team in (home_key, away_key):
            for key in teams[team]:
                teams[team][key] = teams[team][key][-12:]

        if match_date:
            self.last_match_date[home_key] = match_date
            self.last_match_date[away_key] = match_date

        self.trained_n += 1

    def h2h_adjust(
        self,
        h,
        a,
        lh,
        la,
        lg="G",
    ):
        """
        Осторожная поправка по личным встречам.

        Используем только при наличии минимум 6 матчей.
        Эффект дополнительно shrink-ится, поэтому H2H не может
        полностью переопределить основную Poisson-модель.
        """

        alias_key = _canonical_h2h_state_key(lg, h, a)
        raw_key = _h2h_state_key(lg, h, a)
        aliases = getattr(self, "h2h_aliases", {})
        hist = aliases.get(alias_key) if aliases else None
        if hist is None:
            hist = self.h2h.get(raw_key, [])
        n = len(hist)

        if n < 6:
            return lh, la, n

        shrink = min(
            1.0,
            (n - 5) / 8.0,
        )

        avg_diff = sum(hist) / n

        shift = (
            avg_diff
            * 0.04
            * shrink
        )

        new_lh = max(
            0.3,
            lh + shift / 2,
        )

        new_la = max(
            0.25,
            la - shift / 2,
        )

        return new_lh, new_la, n

    def predict(
        self,
        h,
        a,
        lg="G",
        match_date=None,
        cup=False,
        *,
        apply_h2h=True,
        _batch_league_rates=None,
    ) -> dict:
        """
        Строит прогноз до добавления результата текущего матча.

        match_date и cup оставлены в интерфейсе для совместимости
        с остальной системой.
        """

        # add() stores every competition under its canonical uppercase key.
        # Normalize the prediction key too, otherwise a caller passing e.g.
        # "e0" would find the team's state but miss that league's averages,
        # xG history, rho prior/cache and calibration namespace.
        lg = _division_key(lg)
        P0 = self.lp[lg]
        home_key = _team_state_key(lg, h)
        away_key = _team_state_key(lg, a)

        # ---------------------------------------------------------
        # Лиговые средние
        # ---------------------------------------------------------

        # Never borrow fallback averages from other competitions. Sparse
        # competitions shrink only toward neutral football priors, while their
        # own historical scoring rates gain weight as that competition grows.
        if _batch_league_rates is None:
            lh_g, la_g = self._league_goal_rates(lg, match_date)
        else:
            key = (lg, _as_date(match_date))
            if key not in _batch_league_rates:
                _batch_league_rates[key] = self._league_goal_rates(lg, match_date)
            lh_g, la_g = _batch_league_rates[key]

        sh = self.st[home_key]
        sa = self.st[away_key]

        # ---------------------------------------------------------
        # Силы атаки / защиты
        # ---------------------------------------------------------

        # Empirical-Bayes shrinkage toward league scoring rates. Sparse team
        # samples should not create extreme attack/defence multipliers.
        shrink_k = 6.0

        def shrunk_rate(values, dates, league_rate):
            if not values:
                return league_rate
            team_rate = self._m(values, league_rate, dates, match_date)
            return (team_rate * len(values) + shrink_k * league_rate) / (len(values) + shrink_k)

        attack_home = shrunk_rate(sh["hs"], sh["hs_dates"], lh_g) / lh_g
        defense_home = shrunk_rate(sh["hc"], sh["hc_dates"], la_g) / la_g
        attack_away = shrunk_rate(sa["as"], sa["as_dates"], la_g) / la_g
        defense_away = shrunk_rate(sa["ac"], sa["ac_dates"], lh_g) / lh_g

        # xG is blended only when this league has a useful dated sample and
        # the individual team has enough same-venue observations. Missing xG
        # never becomes zero and never disables the goals-based model.
        xg_weights = []
        xg_used = False
        xg_home_samples = len(sh["hs_xg"])
        xg_away_samples = len(sa["as_xg"])
        league_home_xg = None
        league_away_xg = None
        league_xg_n = len(self.lg_hxg.get(lg, []))
        if league_xg_n >= 30:
            league_home_xg = self._m(
                self.lg_hxg[lg], lh_g, self.lg_hxg_dates[lg], match_date)
            league_away_xg = self._m(
                self.lg_axg[lg], la_g, self.lg_axg_dates[lg], match_date)

        def blend_strength(goal_strength, values, dates, league_xg):
            nonlocal xg_used
            if league_xg is None or len(values) < 4 or league_xg <= 0:
                return goal_strength
            xg_strength = self._m(values, league_xg, dates, match_date) / league_xg
            weight = 0.35 * min(1.0, len(values) / 8.0)
            xg_used = True
            xg_weights.append(weight)
            return (1.0 - weight) * goal_strength + weight * xg_strength

        if league_home_xg is not None and league_away_xg is not None:
            attack_home = blend_strength(
                attack_home, sh["hs_xg"], sh["hs_xg_dates"], league_home_xg)
            defense_away = blend_strength(
                defense_away, sa["as_xga"], sa["as_xga_dates"], league_home_xg)
            attack_away = blend_strength(
                attack_away, sa["as_xg"], sa["as_xg_dates"], league_away_xg)
            defense_home = blend_strength(
                defense_home, sh["hs_xga"], sh["hs_xga_dates"], league_away_xg)

        # Use the locally estimated proxy only when genuine xG did not qualify.
        # Its influence is capped at 12% and needs a broader team sample.
        xg_modelled_used = False
        xg_modelled_home_samples = len(sh["hs_pxg"])
        xg_modelled_away_samples = len(sa["as_pxg"])
        xg_modelled_league_samples = len(self.lg_phxg.get(lg, []))
        if (
            not xg_used
            and xg_modelled_league_samples >= 30
            and min(
                len(sh["hs_pxg"]), len(sh["hs_pxga"]),
                len(sa["as_pxg"]), len(sa["as_pxga"]),
            ) >= 8
        ):
            league_proxy_home = self._m(
                self.lg_phxg[lg], lh_g, self.lg_phxg_dates[lg], match_date)
            league_proxy_away = self._m(
                self.lg_paxg[lg], la_g, self.lg_paxg_dates[lg], match_date)
            proxy_weights = []

            def blend_proxy(goal_strength, values, dates, league_xg):
                nonlocal xg_used, xg_modelled_used
                if league_xg <= 0 or not values:
                    return goal_strength
                xg_strength = self._m(values, league_xg, dates, match_date) / league_xg
                weight = 0.12 * min(1.0, len(values) / 8.0)
                xg_used = True
                xg_modelled_used = True
                proxy_weights.append(weight)
                return (1.0 - weight) * goal_strength + weight * xg_strength

            attack_home = blend_proxy(
                attack_home, sh["hs_pxg"], sh["hs_pxg_dates"], league_proxy_home)
            defense_away = blend_proxy(
                defense_away, sa["as_pxga"], sa["as_pxga_dates"], league_proxy_home)
            attack_away = blend_proxy(
                attack_away, sa["as_pxg"], sa["as_pxg_dates"], league_proxy_away)
            defense_home = blend_proxy(
                defense_home, sh["hs_pxga"], sh["hs_pxga_dates"], league_proxy_away)
            xg_weights = proxy_weights

        fh = self._form(home_key)
        fa = self._form(away_key)

        # ---------------------------------------------------------
        # Ожидаемые голы
        # ---------------------------------------------------------

        lam_g_h = max(
            0.3,
            min(
                5.0,
                lh_g
                * attack_home
                * defense_away,
            ),
        )

        lam_g_a = max(
            0.25,
            min(
                4.5,
                la_g
                * attack_away
                * defense_home,
            ),
        )

        # Optional, deliberately disabled-by-default recent-form residual.
        # It is a research feature, not a production adjustment unless a
        # chronological ablation justifies a non-zero configured weight.
        form_weight = float(getattr(self, "form_adjustment_weight", 0.0) or 0.0)
        if form_weight > 0:
            form_delta = max(-1.0, min(1.0, fh - fa))
            lam_g_h = max(
                0.3, min(5.0, lam_g_h * math.exp(form_weight * form_delta))
            )
            lam_g_a = max(
                0.25, min(4.5, lam_g_a * math.exp(-form_weight * form_delta))
            )

        # ---------------------------------------------------------
        # Rest days
        # ---------------------------------------------------------
        # Коэффициенты — приор, не истина: гонять A/B через ledger
        # (self.rest_days_adjustment выключить/включить).
        home_rest = days_since_last_match(
            self.last_match_date.get(home_key), match_date)
        away_rest = days_since_last_match(
            self.last_match_date.get(away_key), match_date)

        def _rest_factor(rest):
            if rest is None:
                return 1.0
            if rest <= 2:
                return 0.94   # <=2 дней отдыха — заметный минус
            if rest == 3:
                return 0.97
            if rest >= 7:
                return 1.02   # полная неделя — лёгкий плюс
            return 1.0

        if self.rest_days_adjustment:
            lam_g_h = max(0.3, lam_g_h * _rest_factor(home_rest))
            lam_g_a = max(0.25, lam_g_a * _rest_factor(away_rest))

        # ---------------------------------------------------------
        # H2H
        # ---------------------------------------------------------

        if apply_h2h:
            lam_h, lam_a, h2h_n = self.h2h_adjust(
                h, a, lam_g_h, lam_g_a, lg=lg,
            )
        else:
            # Counterfactual path for live A/B auditing; do not mutate state.
            lam_h, lam_a = lam_g_h, lam_g_a
            alias_key = _canonical_h2h_state_key(lg, h, a)
            aliases = getattr(self, "h2h_aliases", {})
            h2h_n = len(
                aliases.get(alias_key, self.h2h.get(_h2h_state_key(lg, h, a), []))
            )

        # ---------------------------------------------------------
        # Elo
        # ---------------------------------------------------------

        gh = len(sh["hs"]) + len(sh["as"])
        ga = len(sa["hs"]) + len(sa["as"])

        eh_eff = (
            1500
            + (self.elo.get(home_key, 1500) - 1500)
            * min(1.0, gh / 10.0)
        )

        ea_eff = (
            1500
            + (self.elo.get(away_key, 1500) - 1500)
            * min(1.0, ga / 10.0)
        )

        elo_home = 1 / (
            1
            + 10 ** (
                (ea_eff - eh_eff - 60)
                / 400
            )
        )

        # Вероятность ничьей для Elo-компоненты.
        pde = (
            0.20
            + 0.12
            * (
                1
                - abs(elo_home - 0.5) * 2
            )
        )

        # ---------------------------------------------------------
        # Dixon-Coles / Poisson
        # ---------------------------------------------------------

        # Мемоизация: история меняется только в add(), поэтому
        # оценка rho не должна пересчитываться на каждый predict.
        rho_cache_key = (
            lg,
            len(self.league_scores.get(lg, [])),
            str(match_date)[:10] if match_date is not None else "",
        )
        rho = self._rho_cache.get(rho_cache_key)
        if rho is None:
            rho = (
                estimate_dixon_coles_rho(
                    self.league_scores.get(lg, []),
                    lh_g,
                    la_g,
                    prior_rho=P0["rho"],
                    min_matches=80,
                    prior_strength=40.0,
                    as_of=match_date,
                )
                if self.league_rho_fitting else P0["rho"]
            )
            self._rho_cache[rho_cache_key] = rho
            if len(self._rho_cache) > 500:
                self._rho_cache.clear()

        p1, px, matrix = self._p1px(
            lam_h,
            lam_a,
            rho,
        )

        # ---------------------------------------------------------
        # Объединяем Poisson/DC и Elo
        # ---------------------------------------------------------

        f1 = (
            P0["w_dc"] * p1
            + (1 - P0["w_dc"])
            * elo_home
            * (1 - pde)
        )

        fd = (
            P0["w_dc"] * px
            + (1 - P0["w_dc"])
            * pde
        )

        f2 = max(
            0.0,
            1 - f1 - fd,
        )

        # ---------------------------------------------------------
        # Calibration
        # ---------------------------------------------------------

        c1 = self.calibrate(f1, 0, lg)
        cx = self.calibrate(fd, 1, lg)
        c2 = self.calibrate(f2, 2, lg)

        total_calibrated = c1 + cx + c2 or 1.0

        c1 /= total_calibrated
        cx /= total_calibrated
        c2 /= total_calibrated

        # ---------------------------------------------------------
        # Total / BTTS
        # ---------------------------------------------------------

        over = 1 - sum(
            self._p(
                lam_h + lam_a,
                k,
            )
            for k in range(3)
        )

        N = self.matrix_n

        btts = sum(
            matrix[i][j]
            for i in range(1, N)
            for j in range(1, N)
        )

        games = min(gh, ga)
        league_history_matches = min(len(self.lg_hg.get(lg, [])), len(self.lg_ag.get(lg, [])))
        if league_history_matches == 0:
            model_support_status = "prior_only"
        elif gh == 0 or ga == 0:
            model_support_status = "league_only"
        else:
            model_support_status = "team_supported"

        return {
            "p1": c1,
            "x": cx,
            "p2": c2,

            "p1_raw": f1,
            "x_raw": fd,
            "p2_raw": f2,

            "over": over,
            "btts": btts,

            "M": matrix,

            "lams": (
                lam_h,
                lam_a,
            ),

            "games": games,
            "h2h_n": h2h_n,
            # Explicitly separate a generic competition prior from an evidence-
            # supported team forecast. Consumers must not present prior-only
            # home-leaning probabilities as a match-specific P1 recommendation.
            "league_history_matches": int(league_history_matches),
            "home_team_history_matches": int(gh),
            "away_team_history_matches": int(ga),
            "home_venue_history_matches": int(len(sh["hs"])),
            "away_venue_history_matches": int(len(sa["as"])),
            "model_support_status": model_support_status,
            # A raw probability is not a calibrated confidence estimate.
            # Calibration is competition-specific and only becomes active after
            # sufficient chronological observations in that exact division.
            "probability_calibrated": bool(self.calibrators[_division_key(lg)].trained),
            "calibration_matches": int(self.calibration_counts.get(_division_key(lg), 0)),

            "e": elo_home,
            "pde": pde,
            "rho": rho,
            "home_rest_days": home_rest,
            "away_rest_days": away_rest,
            "xg_used": xg_used,
            "xg_modelled_used": xg_modelled_used,
            "xg_source": "shot_model_v1_proxy" if xg_modelled_used else ("provider" if xg_used else None),
            "xg_home_samples": xg_home_samples,
            "xg_away_samples": xg_away_samples,
            "xg_league_samples": league_xg_n,
            "xg_modelled_home_samples": xg_modelled_home_samples,
            "xg_modelled_away_samples": xg_modelled_away_samples,
            "xg_modelled_league_samples": xg_modelled_league_samples,
            "xg_weight": (sum(xg_weights) / len(xg_weights)) if xg_weights else 0.0,
        }

    def _learn_observed_match(self, item: dict, prediction: dict) -> None:
        """Attach one observed result after its forecast has already been made."""
        hg = float(item["home_goals"])
        ag = float(item["away_goals"])
        if hg > ag:
            outcome = 0
        elif hg == ag:
            outcome = 1
        else:
            outcome = 2

        row = dict(item.get("row") or {})
        division = _division_key(item.get("league") or row.get("Div"))
        self.record_calibration(division, prediction, outcome)

        self.match_count += 1
        row["Div"] = division
        self.add(
            item["home"], item["away"], hg, ag, row,
            match_num=item.get("match_num"),
            total=item.get("total"),
            match_date=item.get("match_date"),
        )

    def learn_batch(self, matches: list[dict]) -> list[dict]:
        """Forecast a same-date batch before ingesting any result from that batch.

        The production trainer uses this for all leagues on a calendar date.
        It prevents one fixture's same-day final score from entering the
        probabilities or calibration targets of another fixture whose kickoff
        order is unknown in the historical CSV.
        """
        if not isinstance(matches, list):
            raise TypeError("matches must be a list of mappings")
        pending = []
        predictions = []
        # All forecasts in the batch see the same league history before any
        # result is applied, so the dated goal rates can be shared.
        league_rates = {}
        for item in matches:
            if not isinstance(item, dict):
                raise TypeError("each match must be a mapping")
            home = str(item.get("home") or "").strip()
            away = str(item.get("away") or "").strip()
            if not home or not away:
                raise ValueError("home and away team names are required")
            try:
                hg = float(item["home_goals"])
                ag = float(item["away_goals"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("completed home/away scores are required") from exc
            if (
                not math.isfinite(hg) or not math.isfinite(ag)
                or hg < 0 or ag < 0 or not hg.is_integer() or not ag.is_integer()
            ):
                raise ValueError("completed scores must be finite non-negative integers")
            league = str(item.get("league") or "G")
            prediction = self.predict(
                home, away, league,
                match_date=item.get("match_date"),
                cup=is_cup(league),
                _batch_league_rates=league_rates,
            )
            clean = dict(item)
            clean.update({
                "home": home, "away": away,
                "home_goals": int(hg), "away_goals": int(ag),
                "league": league,
            })
            pending.append((clean, prediction))
            predictions.append(prediction)

        # No model state, Elo, form, team rates or calibrator targets are changed
        # until every prediction in this batch has been produced.
        for item, prediction in pending:
            self._learn_observed_match(item, prediction)
        return predictions

    def learn_step(
        self,
        h,
        a,
        hg,
        ag,
        row=None,
        lg="G",
        match_num=None,
        total=None,
        match_date=None,
    ) -> dict:
        """Single-match convenience wrapper around the leakage-safe batch API."""
        item = {
            "home": h, "away": a, "home_goals": hg, "away_goals": ag,
            "row": row or {}, "league": lg, "match_num": match_num,
            "total": total, "match_date": match_date,
        }
        return self.learn_batch([item])[0]

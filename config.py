"""config.py — application constants and competition mappings."""
from __future__ import annotations
import os

APP_VERSION = "14.4.19"
# Display-only deployment marker; deliberately excluded from model cache fingerprints.
APP_BUILD_ID = "2026.12.28-form-audit-recovery"
DATA_VERSION = 20

# The favorites panel targets seven forecasts when the schedule contains them.
# Lower-history items remain forecast-only.
MIN_RECOMMENDED_MATCHES = 7
MAX_RECOMMENDED_MATCHES = 10
# Default scan horizon requested for the main dashboard workflow.
DEFAULT_SCAN_HORIZON_DAYS = 3
MAX_SCAN_HORIZON_DAYS = 7
# A strong-looking probability needs a larger venue-specific sample.
# Short samples remain visible as forecasts, but are not labelled strong.
MIN_FAVORITE_HISTORY = 10

# A model forecast is labelled strong at or above this event probability.
# This display classification is separate from Value/EV/Edge/Kelly approval.
STRONG_FORECAST_MIN_PROB = 0.65
BEST_BOARD_MIN_ODDS = 1.50

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(_APP_DIR, "neuro.db")
LOCAL_FILE = os.path.join(_APP_DIR, "neuro_local.json")
DISK_CACHE_DIR = os.path.join(_APP_DIR, "neuro_cache")
os.makedirs(DISK_CACHE_DIR, exist_ok=True)

AUTO_SETTLE_LIMIT = 999
AUTO_SETTLE_THROTTLE_SEC = 900
LLM_DAILY_LIMIT = 20
LLM_TOP_N = 8
ODDS_LIMIT_DAILY = 25

CACHE_TTL = {
    "seasonal": 86400 * 3,
    "tsdb_day": 1800,
    "tsdb_past": 86400 * 3,
    "tsdb_result": 86400,
    "odds": 7200,
    "llm": 86400 * 3,
    "engine": 86400 * 14,
}

LLM_PROVIDERS = {
    # API keys are sent directly to the selected provider; no author-controlled proxy.
    "Groq GPT-OSS 20B": {
        "key_aliases": ["GROQ_API_KEY","groq_api_key"],
        "base": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-20b",
        "key_url": "https://console.groq.com/keys",
    },
    "Groq GPT-OSS 120B": {
        "key_aliases": ["GROQ_API_KEY","groq_api_key"],
        "base": "https://api.groq.com/openai/v1",
        # llama-3.3-70b-versatile was shut down for developer/free tier on 2026-08-16.
        "model": "openai/gpt-oss-120b",
        "key_url": "https://console.groq.com/keys",
    },
    "Gemini (Google, бесплатно)": {
        "key_aliases": ["GEMINI_API_KEY","GOOGLE_API_KEY","gemini_api_key","google_api_key"],
        "base": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-3.8-flash",
        "key_url": "https://aistudio.google.com/apikey",
    },
    "Grok (x.ai)": {
        "base": "https://api.x.ai/v1",
        "model": "grok-4.7",
        "key_url": "https://console.x.ai",
        "key_env": "XAI_API_KEY",
        "key_storage": "xai_api_key",
        "key_session": "xai_api_key_input",
    },
    "OpenRouter (Llama 3.3)": {
        "key_aliases": ["OPENROUTER_API_KEY","openrouter_api_key"],
        "base": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
        "key_url": "https://openrouter.ai/keys",
    },
    "OpenAI (gpt-4o-mini)": {
        "key_aliases": ["OPENAI_API_KEY","openai_api_key"],
        "base": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "key_url": "https://platform.openai.com/api-keys",
    },
    "DeepSeek (дёшево)": {
        "key_aliases": ["DEEPSEEK_API_KEY","deepseek_api_key"],
        "base": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "key_url": "https://platform.deepseek.com/api_keys",
    },
    "Qwen (Alibaba)": {
        "key_aliases": ["DASHSCOPE_API_KEY","QWEN_API_KEY","dashscope_api_key","qwen_api_key"],
        "base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
        "key_url": "https://dashscope.console.aliyun.com/apiKey",
    },
}

# Preserve existing user selections after replacing the retired Llama 3.3 model.
LLM_PROVIDER_ALIASES = {
    "Groq (бесплатно, быстро)": "Groq GPT-OSS 20B",
    "Groq 70B (бесплатно, мощнее)": "Groq GPT-OSS 120B",
}


DEFAULT_LLM_PROVIDER = "Groq GPT-OSS 120B"


def normalize_llm_provider(provider: object) -> str:
    """Migrate saved provider names and default new sessions to Groq GPT-OSS 120B."""
    selected = str(provider or "").strip()
    selected = LLM_PROVIDER_ALIASES.get(selected, selected)
    return selected if selected in LLM_PROVIDERS else DEFAULT_LLM_PROVIDER


def llm_provider_key_config(provider: str) -> dict[str, object]:
    """Return the credential source and optional aliases for the selected LLM provider."""
    config = LLM_PROVIDERS.get(str(provider or ""), {})
    result: dict[str, object] = {
        "env": str(config.get("key_env") or "LLM_API_KEY"),
        "storage": str(config.get("key_storage") or "llm_api_key"),
        "session": str(config.get("key_session") or "llm_api_key_input"),
    }
    aliases = tuple(str(value) for value in config.get("key_aliases", ()) if str(value))
    if aliases:
        result["aliases"] = aliases
    return result


DIV_TO_TSDB = {
    "E0": "4328", "E1": "4329", "D1": "4331", "D2": "4389",
    "I1": "4332", "I2": "4388", "SP1": "4335", "SP2": "4340",
    "F1": "4334", "F2": "4387", "N1": "4337", "B1": "4338",
    "P1": "4344", "T1": "4339", "G1": "4336", "R1": "4357",
    "SC1": "4330", "MLS1": "4346", "BR1": "4351", "AR1": "4354",
    "AT1": "4358", "CH1": "4359", "NO1": "4360", "SE1": "4361",
    "DK1": "4362", "PL1": "4363", "JP1": "4365", "KR1": "4366",
    "MX1": "4367", "CO1": "4368",
    "C1": "4480", "EL": "4481", "EC": "4482",
}

WOMEN_LEAGUE_IDS = {
    "4424": ("W_E0", "WSL"),
    "4483": ("W_SP1", "Liga F"),
    "4484": ("W_F1", "D1 Féminine"),
    "4485": ("W_D1", "Frauen-BL"),
    "4486": ("W_I1", "Serie A Fem"),
    "4487": ("W_C1", "UWCL"),
}

NATIONAL_TEAM_LEAGUES = {
    "4502": ("NT_UNL", "🏆 Лига Наций УЕФА"),
    "4498": ("NT_WCE", "⚽ Отбор ЧМ Европа"),
    "4501": ("NT_WCC", "⚽ Отбор ЧМ Юж. Америка"),
    "4499": ("NT_WCA", "⚽ Отбор ЧМ Азия"),
    "4500": ("NT_WCF", "⚽ Отбор ЧМ Африка"),
    "4503": ("NT_WCN", "⚽ Отбор ЧМ Сев. Америка"),
    "4497": ("NT_EQ", "🇪🇺 Отбор Евро"),
    "4504": ("NT_CA", "🏆 Копа Америка"),
    "4505": ("NT_ACN", "🏆 Кубок Африки"),
    "4506": ("NT_ASC", "🏆 Кубок Азии"),
    "4507": ("NT_FR", "🤝 Товарищеские"),
    "4508": ("NT_EURO", "🏆 Чемпионат Европы"),
    "4509": ("NT_WC", "🏆 Чемпионат Мира"),
}

DIV_NAMES = {
    "E0": "🏴󠁧󠁢󠁥󠁮󠁧󠁿 АПЛ", "E1": "🏴󠁧󠁢󠁥󠁮󠁧󠁿 Чемпионшип",
    "E2": "🏴 Англия · Лига 1", "E3": "🏴 Англия · Лига 2",
    "D1": "🇩🇪 Бундеслига", "D2": "🇩🇪 2.Бундеслига",
    "I1": "🇮🇹 Серия A", "I2": "🇮🇹 Серия B",
    "SP1": "🇪🇸 Ла Лига", "SP2": "🇪🇸 Сегунда",
    "F1": "🇫🇷 Лига 1", "F2": "🇫🇷 Лига 2",
    "N1": "🇳🇱 Эредивизи", "B1": "🇧🇪 Про-лига",
    "P1": "🇵🇹 Примейра", "T1": "🇹🇷 Суперлига",
    "G1": "🇬🇷 Греция", "R1": "🇷🇺 РПЛ",
    "SC1": "🏴󠁧󠁢󠁳󠁣󠁴󠁿 Шотландия", "MLS1": "🇺🇸 MLS",
    "BR1": "🇧🇷 Бразилия", "AR1": "🇦🇷 Аргентина",
    "AT1": "🇦🇹 Австрия", "CH1": "🇨🇭 Швейцария",
    "NO1": "🇳🇴 Норвегия", "SE1": "🇸🇪 Швеция",
    "DK1": "🇩🇰 Дания", "PL1": "🇵🇱 Польша",
    "JP1": "🇯🇵 Япония", "KR1": "🇰🇷 Корея",
    "MX1": "🇲🇽 Мексика", "CO1": "🇨🇴 Колумбия",
    "C1": "🏆 ЛЧ", "EL": "🏆 ЛЕ", "EC": "🏆 ЛК",
    "W_E0": "🏴󠁧󠁢󠁥󠁮󠁧󠁿 WSL (Ж)", "W_SP1": "🇪🇸 Liga F (Ж)",
    "W_F1": "🇫🇷 D1 Féminine (Ж)", "W_D1": "🇩🇪 Frauen-BL (Ж)",
    "W_I1": "🇮🇹 Serie A Fem (Ж)", "W_C1": "🏆 UWCL (Ж)",
    "NT_UNL": "🏆 Лига Наций", "NT_WCE": "⚽ Отбор ЧМ ЕС",
    "NT_WCC": "⚽ Отбор ЧМ ЮА", "NT_WCA": "⚽ Отбор ЧМ АЗ",
    "NT_WCF": "⚽ Отбор ЧМ АФ", "NT_WCN": "⚽ Отбор ЧМ СА",
    "NT_EQ": "🇪🇺 Отбор Евро", "NT_CA": "🏆 Копа Америка",
    "NT_ACN": "🏆 Кубок Африки", "NT_ASC": "🏆 Кубок Азии",
    "NT_FR": "🤝 Товарищеские", "NT_EURO": "🏆 Евро",
    "NT_WC": "🏆 ЧМ",
}

DIV_TO_ODDS = {
    "E0": "soccer_epl", "E1": "soccer_efl_champ",
    "D1": "soccer_germany_bundesliga", "D2": "soccer_germany_bundesliga2",
    "I1": "soccer_italy_serie_a", "I2": "soccer_italy_serie_b",
    "SP1": "soccer_spain_la_liga", "SP2": "soccer_spain_segunda",
    "F1": "soccer_france_ligue_one", "F2": "soccer_france_ligue_two",
    "N1": "soccer_netherlands_eredivisie", "B1": "soccer_belgium_first_div",
    "P1": "soccer_portugal_primeira_liga", "T1": "soccer_turkey_super_league",
    "G1": "soccer_greece_super_league",
    "C1": "soccer_uefa_champs_league", "EL": "soccer_uefa_europa_league",
}

STADIUM_WALLS = {
    "E0": "linear-gradient(135deg, rgba(30,64,175,.55), rgba(15,23,42,.95))",
    "E1": "linear-gradient(135deg, rgba(37,99,235,.45), rgba(15,23,42,.95))",
    "SP1": "linear-gradient(135deg, rgba(220,38,38,.55), rgba(15,23,42,.95))",
    "SP2": "linear-gradient(135deg, rgba(239,68,68,.45), rgba(15,23,42,.95))",
    "I1": "linear-gradient(135deg, rgba(22,163,74,.55), rgba(15,23,42,.95))",
    "I2": "linear-gradient(135deg, rgba(34,197,94,.45), rgba(15,23,42,.95))",
    "D1": "linear-gradient(135deg, rgba(202,138,4,.55), rgba(15,23,42,.95))",
    "D2": "linear-gradient(135deg, rgba(234,179,8,.45), rgba(15,23,42,.95))",
    "F1": "linear-gradient(135deg, rgba(37,99,235,.55), rgba(30,58,138,.55))",
    "F2": "linear-gradient(135deg, rgba(59,130,246,.45), rgba(30,58,138,.45))",
    "N1": "linear-gradient(135deg, rgba(249,115,22,.55), rgba(15,23,42,.95))",
    "B1": "linear-gradient(135deg, rgba(202,138,4,.45), rgba(120,53,15,.55))",
    "P1": "linear-gradient(135deg, rgba(22,163,74,.55), rgba(220,38,38,.45))",
    "T1": "linear-gradient(135deg, rgba(220,38,38,.55), rgba(202,138,4,.45))",
    "G1": "linear-gradient(135deg, rgba(59,130,246,.55), rgba(15,23,42,.95))",
    "R1": "linear-gradient(135deg, rgba(220,38,38,.55), rgba(30,58,138,.55))",
    "C1": "linear-gradient(135deg, rgba(139,92,246,.55), rgba(15,23,42,.95))",
    "EL": "linear-gradient(135deg, rgba(249,115,22,.55), rgba(15,23,42,.95))",
    "EC": "linear-gradient(135deg, rgba(34,197,94,.55), rgba(15,23,42,.95))",
    "DEFAULT": "linear-gradient(135deg, rgba(71,85,105,.55), rgba(15,23,42,.95))",
}

TEAM_TRANSLATIONS = {
    "Manchester United": "Манчестер Юнайтед",
    "Manchester City": "Манчестер Сити",
    "Liverpool": "Ливерпуль", "Arsenal": "Арсенал", "Chelsea": "Челси",
    "Tottenham": "Тоттенхэм", "Newcastle": "Ньюкасл", "Aston Villa": "Астон Вилла",
    "Brighton": "Брайтон", "West Ham": "Вест Хэм", "Everton": "Эвертон",
    "Real Madrid": "Реал Мадрид", "Barcelona": "Барселона",
    "Atletico Madrid": "Атлетико Мадрид", "Sevilla": "Севилья",
    "Inter": "Интер", "AC Milan": "Милан", "Juventus": "Ювентус",
    "Napoli": "Наполи", "Roma": "Рома", "Lazio": "Лацио", "Atalanta": "Аталанта",
    "Bayern Munich": "Бавария", "Borussia Dortmund": "Боруссия Дортмунд",
    "RB Leipzig": "РБ Лейпциг", "Bayer Leverkusen": "Байер Леверкузен",
    "PSG": "ПСЖ", "Paris Saint-Germain": "ПСЖ", "Marseille": "Марсель",
    "Lyon": "Лион", "Monaco": "Монако", "Lille": "Лилль",
    "Zenit": "Зенит", "Spartak Moscow": "Спартак", "CSKA Moscow": "ЦСКА",
    "FC Porto": "Порту", "Benfica": "Бенфика", "Sporting CP": "Спортинг",
    "Ajax": "Аякс", "PSV": "ПСВ", "Feyenoord": "Фейеноорд",
    "Celtic": "Селтик", "Rangers": "Рейнджерс",
    "Flamengo": "Фламенго", "Palmeiras": "Палмейрас",
    "Boca Juniors": "Бока Хуниорс", "River Plate": "Ривер Плейт",
    "Galatasaray": "Галатасарай", "Fenerbahçe": "Фенербахче",
    "England": "Англия", "France": "Франция", "Germany": "Германия",
    "Spain": "Испания", "Italy": "Италия", "Portugal": "Португалия",
    "Brazil": "Бразилия", "Argentina": "Аргентина", "Uruguay": "Уругвай",
    "Colombia": "Колумбия", "Chile": "Чили", "Mexico": "Мексика",
    "USA": "США", "Canada": "Канада", "Japan": "Япония",
    "South Korea": "Южная Корея", "Australia": "Австралия",
    "Morocco": "Марокко", "Senegal": "Сенегал", "Egypt": "Египет",
    "Nigeria": "Нигерия", "Cameroon": "Камерун",
    "Saudi Arabia": "Саудовская Аравия", "Iran": "Иран",
    "Russia": "Россия", "Ukraine": "Украина", "Poland": "Польша",
    "Czech Republic": "Чехия", "Sweden": "Швеция", "Norway": "Норвегия",
    "Denmark": "Дания", "Finland": "Финляндия", "Iceland": "Исландия",
    "Netherlands": "Голландия", "Belgium": "Бельгия", "Switzerland": "Швейцария",
    "Austria": "Австрия", "Croatia": "Хорватия", "Serbia": "Сербия",
    "Turkey": "Турция", "Greece": "Греция", "Romania": "Румыния",
    "Hungary": "Венгрия", "Wales": "Уэльс", "Scotland": "Шотландия",
    "Ireland": "Ирландия",
}

FOOTBALL_DATA_ORG_HOST = "api.football-data.org"
FOOTBALL_DATA_ORG_DAILY_LIMIT = 100

DIV_TO_FDORG = {
    "E0": "PL", "E1": "ELC", "SP1": "PD", "I1": "SA",
    "D1": "BL1", "F1": "FL1", "N1": "DED", "P1": "PPL", "C1": "CL",
}
FDORG_TO_DIV = {v: k for k, v in DIV_TO_FDORG.items()}

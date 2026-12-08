"""
FPL Comeback Assistant Configuration
"""

# Your FPL Team ID (find it in your team URL: https://fantasy.premierleague.com/entry/YOUR_ID/event/1)
TEAM_ID = 7804745  # Najm's team (FC zbeeb) - 2026-27 season entry ID
# NOTE: old ID 7907269 got recycled to a different manager after last season's
# entry lapsed. If this ever looks wrong again, re-verify via
# https://fantasy.premierleague.com/api/entry/<id>/ (check player_first_name).

# Current gameweek (will be auto-detected if None)
CURRENT_GW = None

# Scoring weights for player evaluation
SCORING_WEIGHTS = {
    "form": 0.25,
    "xgi_per_90": 0.20,
    "fixture_ease": 0.20,
    "value_score": 0.15,
    "ict_index": 0.10,
    "minutes_security": 0.10,
}

# Position-specific weight profiles for the enhanced scoring model
# BACKTEST PROVEN (20 GWs): Pure ownership beats ALL multi-factor models
# Ownership: 0.283 rank corr, 4.9 Top10 avg - the backtest winner
# Strategy: 100% ownership for selection, xGI for captaincy
POSITION_WEIGHTS = {
    "GKP": {
        "ep_next": 0.00,
        "form": 0.00,
        "fixture_ease": 0.00,
        "defensive": 0.00,
        "value_score": 0.00,
        "minutes_security": 0.00,
        "ownership": 1.00,  # PURE OWNERSHIP - 20 GW backtest winner
        "recent_points": 0.00,
        "understat_xg": 0.00,  # Understat xG/90 (disabled until tuned)
        "understat_xa": 0.00,  # Understat xA/90 (disabled until tuned)
    },
    "DEF": {
        "ep_next": 0.00,
        "form": 0.00,
        "xgi_per_90": 0.00,
        "fixture_ease": 0.00,
        "defensive": 0.00,
        "value_score": 0.00,
        "minutes_security": 0.00,
        "ownership": 1.00,  # PURE OWNERSHIP - 20 GW backtest winner
        "recent_points": 0.00,
        "understat_xg": 0.00,
        "understat_xa": 0.00,
    },
    "MID": {
        "ep_next": 0.00,
        "form": 0.00,
        "xgi_per_90": 0.00,
        "fixture_ease": 0.00,
        "ict_position": 0.00,
        "value_score": 0.00,
        "minutes_security": 0.00,
        "ownership": 1.00,  # PURE OWNERSHIP - 20 GW backtest winner
        "recent_points": 0.00,
        "understat_xg": 0.00,
        "understat_xa": 0.00,
    },
    "FWD": {
        "ep_next": 0.00,
        "form": 0.00,
        "xgi_per_90": 0.00,
        "fixture_ease": 0.00,
        "ict_position": 0.00,
        "value_score": 0.00,
        "minutes_security": 0.00,
        "ownership": 1.00,  # PURE OWNERSHIP - 20 GW backtest winner
        "recent_points": 0.00,
        "understat_xg": 0.00,
        "understat_xa": 0.00,
    },
}

# Captain selection strategy
# BACKTEST PROVEN: xGI beats ownership for captaincy (7.3 vs 7.1 pts/week)
CAPTAIN_USE_XGI = True  # Use xGI ranking for captain picks

# Position-specific xGI multipliers (converts xGI/90 to 0-10 scale)
XGI_POSITION_MULTIPLIERS = {"GKP": 25.0, "DEF": 20.0, "MID": 12.5, "FWD": 11.0}

# Fixture recency decay weights: GW+1 through GW+5
# Softened decay for better multi-week planning
FIXTURE_DECAY_WEIGHTS = [1.0, 0.85, 0.70, 0.55, 0.45]

# Interaction term weights (bonuses for multiplicative effects)
# DISABLED: Pure ownership backtest winner had no interactions
TEAM_FORM_INTERACTION_WEIGHT = 0.00  # Team form × fixture ease
OWNERSHIP_FORM_INTERACTION_WEIGHT = 0.00  # Ownership × form (popular + hot = delivers)

# Pure ownership mode: disable ALL bonuses (set_piece, bonus_magnet, transfer_momentum)
# BACKTEST PROVEN: Pure ownership beats all fancy bonus systems
PURE_OWNERSHIP_MODE = True

# Lineup selection weights — used ONLY for starting XI vs bench decisions
# Different from transfer weights: optimizes for single-GW expected points,
# not long-term squad value.
LINEUP_SCORER_VERSION = "v2"  # "v1" or "v2"

LINEUP_WEIGHTS_V1 = {
    "ep_next": 0.308,
    "form": 0.038,
    "fixture_ease": 0.308,
    "minutes_security": 0.038,
    "recent_points": 0.308,
}

LINEUP_WEIGHTS_V2 = {
    "ep_next": 0.093,
    "form": 0.090,
    "fixture_ease": 0.444,
    "minutes_security": 0.072,
    "recent_points": 0.053,
    "opp_defensive_context": 0.026,
    "dgw_bonus": 0.096,
    "ownership_risk": 0.127,
}

LINEUP_WEIGHTS = LINEUP_WEIGHTS_V2 if LINEUP_SCORER_VERSION == "v2" else LINEUP_WEIGHTS_V1

# Differential thresholds
DIFFERENTIAL_MAX_OWNERSHIP = 10.0  # Players owned by less than 10%
DIFFERENTIAL_MIN_FORM = 4.0  # Minimum form score
DIFFERENTIAL_MIN_MINUTES = 60  # Minimum minutes per game

# Fixture lookahead (number of gameweeks to analyze)
FIXTURE_LOOKAHEAD = 5

# Cache settings
CACHE_EXPIRY_HOURS = 6  # How long to cache API data

# News sources
NEWS_RSS_URL = "https://www.fantasyfootballscout.co.uk/feed/"
INJURIES_URL = "https://www.fantasyfootballscout.co.uk/fantasy-football-injuries/"
TEAM_NEWS_URL = "https://www.fantasyfootballscout.co.uk/team-news/"

# Expected blank and double gameweeks (update as season progresses)
# These are ONLY used as fallback when API fixtures are incomplete.
# Once fixtures are confirmed (10 per GW), these are ignored.
EXPECTED_BGW = []  # No blank GW confirmed as of GW9 check (2026-10-30) - GW31 was a stale
# guess from early-season; live API now shows 10/10 fixtures through at least GW33.
# Blank/double GWs typically only get locked in a few weeks out once FA Cup replays
# and rescheduled fixtures are resolved - re-check live fixture counts periodically
# rather than trusting this list.
EXPECTED_DGW = []  # No confirmed DGWs

# Display settings
TOP_TRANSFERS = 5  # Number of transfer suggestions to show
TOP_CAPTAINS = 3  # Number of captain options to show
TOP_DIFFERENTIALS = 5  # Number of differentials per position

# Chip planning
CHIP_PLAN_ENABLED = True

# Understat xG/xA integration
UNDERSTAT_ENABLED = True

# Bench strength: controls how much lineup optimization hedges for auto-subs
# Uses positional auto-sub probabilities (first sub more likely to play than third)
# 0.0 = pure starting XI optimization, 1.0 = full auto-sub probability weighting
BENCH_STRENGTH = 0.15

# Auto-sub probabilities by bench position (outfield only, GKP bench is separate)
# Position 1 (first sub) is most likely to come on
BENCH_SUB_PROBABILITIES = [0.25, 0.10, 0.05]

# Debug mode (set via --debug flag)
DEBUG = False

# Auto-mode defaults
AUTO_MAX_HITS = 1  # Max hits allowed (each hit = -4 pts)
AUTO_MIN_SCORE_GAIN_FREE = 0.5  # Min score gain for free transfers
AUTO_MIN_SCORE_GAIN_HIT = 1.5  # Min score gain for hit transfers
AUTO_MAX_TRANSFERS = 2  # Max total transfers per week
AUTO_RISK_LEVEL = "balanced"  # conservative, balanced, aggressive

# Protect-vs-gain balance for the mini-league.
# "auto" sets it each week from the points gaps to the managers just above and below you.
# Or set a number: 0.25 = mostly protect your position, 0.75 = mostly chase the places above.
LEAGUE_BALANCE = "auto"
LEAGUE_NEARBY_WINDOW = 40  # rivals within this many points count as targets/threats
# How much better (in expected points) a "sword" (differential) captain must look before it
# takes the armband from the "shield" (the pick nearby rivals own). Scaled by balance:
# margin = CAPTAIN_SWORD_MARGIN * (1 - balance)  ->  ~15% at a 50/50 balance.
CAPTAIN_SWORD_MARGIN = 0.30
# Bigger free-transfer counts can be overridden if FPL hands out a one-off top-up
FREE_TRANSFERS_OVERRIDE = None

# Differential captaincy mode: auto adjusts based on league gap
# "auto" = aggressive if >100 pts behind, balanced if 50-100, safe if <50 or leading
# "aggressive" = always chase, "safe" = always protect, "off" = no league adjustments
CAPTAIN_DIFFERENTIAL_MODE = "auto"

# Mode-specific multipliers for captain adjustments
CAPTAIN_MODE_MULTIPLIERS = {
    "aggressive": {
        "fade": 0.65,           # Heavy fade on rival captains
        "target": 1.20,         # Boost league differentials
        "safe_diff": 1.45,      # Big boost for world-backed, league-ignored
        "trending": 1.35,       # Trending differentials
        "ceiling": 1.20,        # Bonus for explosive players (high dreamteam_count)
    },
    "balanced": {
        "fade": 0.85,
        "target": 1.15,
        "safe_diff": 1.30,
        "trending": 1.25,
        "ceiling": 1.0,
    },
    "safe": {
        "fade": 0.95,           # Barely fade — match the field
        "target": 1.05,
        "safe_diff": 1.10,
        "trending": 1.05,
        "ceiling": 1.0,
    },
}

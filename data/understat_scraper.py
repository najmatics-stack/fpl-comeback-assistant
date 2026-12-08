"""
Understat xG/xA scraper — fetches advanced expected stats from understat.com
and maps them to FPL player IDs for enhanced scoring.
"""

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

import aiohttp

from data.cache import Cache
from data.fpl_api import Player

import config

# Understat uses different team names than FPL — map short_name -> understat name
FPL_TO_UNDERSTAT_TEAM = {
    "ARS": "Arsenal",
    "AVL": "Aston Villa",
    "BOU": "Bournemouth",
    "BRE": "Brentford",
    "BHA": "Brighton",
    "BUR": "Burnley",
    "CHE": "Chelsea",
    "CRY": "Crystal Palace",
    "EVE": "Everton",
    "FUL": "Fulham",
    "LEE": "Leeds",
    "LIV": "Liverpool",
    "MCI": "Manchester City",
    "MUN": "Manchester United",
    "NEW": "Newcastle United",
    "NFO": "Nottingham Forest",
    "SUN": "Sunderland",
    "TOT": "Tottenham",
    "WHU": "West Ham",
    "WOL": "Wolverhampton Wanderers",
}

# Reverse map for lookups
UNDERSTAT_TO_FPL_TEAM = {v: k for k, v in FPL_TO_UNDERSTAT_TEAM.items()}

UNDERSTAT_API_URL = "https://understat.com/main/getPlayersStats/epl/2024"
UNDERSTAT_PAGE_URL = "https://understat.com/league/EPL/2024"
CACHE_KEY = "understat_players_2024"


@dataclass
class UnderstatPlayerStats:
    """Per-player advanced stats from Understat"""

    player_name: str
    team: str
    games: int
    minutes: int
    goals: int
    assists: int
    xG: float
    xA: float
    xG_per_90: float
    xA_per_90: float
    xGI_per_90: float


class UnderstatScraper:
    """Scrapes Understat EPL data and maps to FPL players."""

    def __init__(self):
        self.cache = Cache()

    async def fetch_understat_data(self) -> List[Dict[str, Any]]:
        """Fetch player stats from Understat's internal API.

        Uses the POST endpoint at /main/getPlayersStats/ which returns
        JSON directly without needing to parse HTML/JS.

        Returns:
            List of player dicts from Understat, or empty list on failure.
        """
        # Check cache first
        cached = self.cache.get(CACHE_KEY)
        if cached:
            return cached

        try:
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                "Content-Type": "application/x-www-form-urlencoded",
                "Referer": UNDERSTAT_PAGE_URL,
                "X-Requested-With": "XMLHttpRequest",
            }

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    UNDERSTAT_API_URL,
                    headers=headers,
                    data={"league": "EPL", "season": "2024"},
                ) as resp:
                    if resp.status != 200:
                        if config.DEBUG:
                            print(
                                f"   [understat] HTTP {resp.status} from API"
                            )
                        return []
                    # Understat returns text/javascript content-type
                    text = await resp.text()
                    data = json.loads(text)

            if not data.get("success"):
                if config.DEBUG:
                    print("   [understat] API returned error")
                return []

            players_data = data.get("players", [])

            # Cache the result
            self.cache.set(CACHE_KEY, players_data)

            if config.DEBUG:
                print(f"   [understat] Fetched {len(players_data)} players")

            return players_data

        except Exception as e:
            if config.DEBUG:
                print(f"   [understat] Fetch failed: {e}")
            return []

    def _parse_player_stats(
        self, raw: Dict[str, Any]
    ) -> Optional[UnderstatPlayerStats]:
        """Parse a single Understat player dict into our dataclass."""
        try:
            minutes = int(raw.get("time", 0))
            games = int(raw.get("games", 0))
            goals = int(raw.get("goals", 0))
            assists = int(raw.get("assists", 0))
            xg = float(raw.get("xG", 0))
            xa = float(raw.get("xA", 0))

            if minutes >= 90:
                nineties = minutes / 90
                xg_per_90 = xg / nineties
                xa_per_90 = xa / nineties
                xgi_per_90 = (xg + xa) / nineties
            else:
                xg_per_90 = 0.0
                xa_per_90 = 0.0
                xgi_per_90 = 0.0

            # Handle multi-team entries (e.g., "Arsenal,Fulham" for transferred players)
            # Use last team (most recent club)
            team_raw = raw.get("team_title", "")
            team = team_raw.split(",")[-1].strip() if team_raw else ""

            return UnderstatPlayerStats(
                player_name=raw.get("player_name", ""),
                team=team,
                games=games,
                minutes=minutes,
                goals=goals,
                assists=assists,
                xG=xg,
                xA=xa,
                xG_per_90=xg_per_90,
                xA_per_90=xa_per_90,
                xGI_per_90=xgi_per_90,
            )
        except (ValueError, TypeError):
            return None

    def _normalize_name(self, name: str) -> str:
        """Normalize a player name for matching (lowercase, strip accents/diacritics)."""
        import unicodedata

        # NFD decomposition strips diacritics when we filter combining chars
        nfkd = unicodedata.normalize("NFKD", name.lower())
        return "".join(c for c in nfkd if not unicodedata.combining(c)).strip()

    def _match_player(
        self,
        understat_name: str,
        understat_team: str,
        fpl_players_by_team: Dict[str, List[Player]],
    ) -> Optional[int]:
        """Match an Understat player to an FPL player ID.

        Strategy:
        1. Exact last-name match within same team
        2. Fuzzy match (SequenceMatcher > 0.7) as fallback

        Returns:
            FPL player ID if matched, None otherwise.
        """
        fpl_team_code = UNDERSTAT_TO_FPL_TEAM.get(understat_team)
        if not fpl_team_code:
            return None

        candidates = fpl_players_by_team.get(fpl_team_code, [])
        if not candidates:
            return None

        norm_understat = self._normalize_name(understat_name)
        understat_parts = norm_understat.split()
        understat_last = understat_parts[-1] if understat_parts else ""

        # Pass 1: exact last-name match on web_name or second_name
        for p in candidates:
            norm_web = self._normalize_name(p.web_name)
            norm_full = self._normalize_name(p.name)  # "first_name second_name"
            full_parts = norm_full.split()
            fpl_last = full_parts[-1] if full_parts else ""

            # Direct web_name match
            if norm_web == norm_understat or norm_web == understat_last:
                return p.id

            # Last name match
            if understat_last and fpl_last and understat_last == fpl_last:
                return p.id

        # Pass 2: fuzzy match on full name
        best_score = 0.0
        best_id = None
        for p in candidates:
            norm_full = self._normalize_name(p.name)
            ratio = SequenceMatcher(None, norm_understat, norm_full).ratio()
            if ratio > best_score:
                best_score = ratio
                best_id = p.id

        if best_score >= 0.7 and best_id is not None:
            return best_id

        return None

    async def get_mapped_stats(
        self, fpl_players: List[Player]
    ) -> Dict[int, UnderstatPlayerStats]:
        """Fetch Understat data and map to FPL player IDs.

        Args:
            fpl_players: List of FPL Player objects to map against.

        Returns:
            Dict mapping FPL player ID -> UnderstatPlayerStats.
            Returns empty dict if scraping fails.
        """
        raw_data = await self.fetch_understat_data()
        if not raw_data:
            return {}

        # Group FPL players by team short_name for efficient matching
        fpl_by_team: Dict[str, List[Player]] = {}
        for p in fpl_players:
            fpl_by_team.setdefault(p.team, []).append(p)

        result: Dict[int, UnderstatPlayerStats] = {}
        matched = 0
        unmatched = 0

        for raw_player in raw_data:
            stats = self._parse_player_stats(raw_player)
            if stats is None or stats.minutes < 90:
                continue

            fpl_id = self._match_player(
                stats.player_name, stats.team, fpl_by_team
            )
            if fpl_id is not None:
                result[fpl_id] = stats
                matched += 1
            else:
                unmatched += 1

        if config.DEBUG:
            print(
                f"   [understat] Mapped {matched} players, "
                f"{unmatched} unmatched (< 90 min excluded)"
            )

        return result

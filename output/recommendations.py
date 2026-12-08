"""
Recommendation engine - generates transfer, captain, and strategic advice
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


from data.fpl_api import FPLDataFetcher, Player
from data.news_scraper import NewsScraper
from analysis.player_scorer import PlayerScorer, ScoredPlayer
from analysis.fixture_analyzer import FixtureAnalyzer
from analysis.differential import DifferentialFinder, Differential
from analysis.chip_optimizer import ChipOptimizer, ChipStrategy
from analysis.league_spy import LeagueIntel

import config


@dataclass
class TransferRecommendation:
    """A recommended transfer"""

    player_out: ScoredPlayer
    player_in: ScoredPlayer
    score_gain: float
    price_diff: float
    reason: str
    role: str = ""  # "GAIN" (managers above don't own), "COVER" (nearby rivals own), or ""
    is_hit: bool = False  # beyond your free transfers: costs -4


@dataclass
class CaptainPick:
    """A captain recommendation"""

    player: ScoredPlayer
    expected_points: float
    reason: str
    fixture_info: str
    mode: str = ""  # Differential captaincy mode used: aggressive/balanced/safe/off
    role: str = ""  # "SHIELD" (nearby rivals own him), "SWORD" (differential), or ""


@dataclass
class FullRecommendation:
    """Complete set of recommendations"""

    gameweek: int
    injury_alerts: List[Tuple[str, str, str]]  # (name, status, details)
    transfers: List[TransferRecommendation]
    captain_picks: List[CaptainPick]
    differentials: Dict[str, List[Differential]]
    chip_strategy: ChipStrategy
    fixture_summary: str
    free_transfers: int = 1
    bank: float = 0.0
    squad_ids: List[int] = field(default_factory=list)


@dataclass
class TransferPlan:
    """A transfer plan option for interactive auto mode"""

    label: str  # "conservative", "balanced", "aggressive"
    display_label: str  # "A: CONSERVATIVE", etc.
    transfers: List[TransferRecommendation]
    total_score_gain: float
    hit_cost: int  # 0, -4, -8
    is_recommended: bool


class RecommendationEngine:
    """Generates comprehensive FPL recommendations"""

    def __init__(
        self,
        fpl_data: FPLDataFetcher,
        player_scorer: PlayerScorer,
        fixture_analyzer: FixtureAnalyzer,
        differential_finder: DifferentialFinder,
        chip_optimizer: ChipOptimizer,
        news_scraper: Optional[NewsScraper] = None,
        league_intel: Optional[LeagueIntel] = None,
    ):
        self.fpl = fpl_data
        self.scorer = player_scorer
        self.fixtures = fixture_analyzer
        self.differentials = differential_finder
        self.chips = chip_optimizer
        self.news = news_scraper
        self.league_intel = league_intel

    def get_injury_alerts(
        self, squad_player_ids: Optional[List[int]] = None
    ) -> List[Tuple[str, str, str]]:
        """Get injury/availability alerts"""
        alerts = []

        if squad_player_ids:
            # Check specific squad
            for pid in squad_player_ids:
                player = self.fpl.get_player(pid)
                if player:
                    sp = self.scorer.score_player(player)
                    if sp.availability != "fit":
                        icon = {"doubt": "⚠️", "injured": "❌", "suspended": "🚫"}.get(
                            sp.availability, "?"
                        )
                        alerts.append(
                            (
                                f"{icon} {player.web_name}",
                                sp.availability.upper(),
                                sp.injury_details or player.news or "No details",
                            )
                        )
        else:
            # Check all players with issues
            for player in self.fpl.get_all_players():
                if player.status != "a" or (
                    player.chance_of_playing is not None
                    and player.chance_of_playing < 100
                ):
                    # Only include notable players (high ownership or points)
                    if player.selected_by_percent > 5 or player.total_points > 50:
                        sp = self.scorer.score_player(player)
                        if sp.availability != "fit":
                            icon = {
                                "doubt": "⚠️",
                                "injured": "❌",
                                "suspended": "🚫",
                            }.get(sp.availability, "?")
                            alerts.append(
                                (
                                    f"{icon} {player.web_name} ({player.team})",
                                    sp.availability.upper(),
                                    sp.injury_details or player.news or "No details",
                                )
                            )

        # Sort: injured/suspended first, then doubtful
        status_order = {"INJURED": 0, "SUSPENDED": 1, "DOUBT": 2}
        alerts.sort(key=lambda x: status_order.get(x[1], 3))

        return alerts[:15]  # Limit to top 15

    def _get_squad_team_counts(self, squad_ids: List[int]) -> Dict[int, int]:
        """Count players per team in current squad"""
        counts: Dict[int, int] = {}
        for pid in squad_ids:
            player = self.fpl.get_player(pid)
            if player:
                counts[player.team_id] = counts.get(player.team_id, 0) + 1
        return counts

    def _get_squad_position_counts(self, squad_ids: List[int]) -> Dict[str, int]:
        """Count players per position in current squad"""
        counts: Dict[str, int] = {}
        for pid in squad_ids:
            player = self.fpl.get_player(pid)
            if player:
                counts[player.position] = counts.get(player.position, 0) + 1
        return counts

    def _would_violate_rules(
        self,
        player_in_id: int,
        player_out_id: int,
        squad_ids: List[int],
        pending_transfers: List[TransferRecommendation],
    ) -> bool:
        """Check if a transfer would violate FPL rules"""
        player_in = self.fpl.get_player(player_in_id)
        player_out = self.fpl.get_player(player_out_id)
        if not player_in or not player_out:
            return True

        # Build effective squad state after pending transfers
        effective_ids = set(squad_ids)
        for tr in pending_transfers:
            effective_ids.discard(tr.player_out.player.id)
            effective_ids.add(tr.player_in.player.id)
        effective_ids.discard(player_out_id)
        effective_ids.add(player_in_id)

        # Rule 1: Max 3 players per team (check ALL teams, not just incoming)
        team_counts: Dict[int, int] = {}
        for pid in effective_ids:
            p = self.fpl.get_player(pid)
            if p:
                team_counts[p.team_id] = team_counts.get(p.team_id, 0) + 1

        for tid, count in team_counts.items():
            if count > 3:
                return True

        # Rule 2: Position limits (2 GKP, 5 DEF, 5 MID, 3 FWD)
        pos_limits = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
        pos_counts: Dict[str, int] = {}
        for pid in effective_ids:
            p = self.fpl.get_player(pid)
            if p:
                pos_counts[p.position] = pos_counts.get(p.position, 0) + 1

        if pos_counts.get(player_in.position, 0) > pos_limits.get(
            player_in.position, 5
        ):
            return True

        # Rule 3: Squad size must stay at 15
        if len(effective_ids) != 15:
            return True

        return False

    def _get_over_limit_teams(self, squad_ids: List[int]) -> Dict[int, int]:
        """Find teams with more than 3 players in the squad"""
        team_counts: Dict[int, int] = {}
        for pid in squad_ids:
            p = self.fpl.get_player(pid)
            if p:
                team_counts[p.team_id] = team_counts.get(p.team_id, 0) + 1
        return {tid: count for tid, count in team_counts.items() if count > 3}

    def get_transfer_recommendations(
        self,
        current_squad_ids: List[int],
        budget: float = 0.0,
        free_transfers: int = 1,
        limit: int = 5,
        min_gain_free: float = 0.5,
        min_gain_hit: float = 1.5,
        locked_ids: Optional[Set[int]] = None,
    ) -> List[TransferRecommendation]:
        """Generate transfer recommendations respecting all FPL rules"""
        recommendations: List[TransferRecommendation] = []
        # O(1) duplicate tracking sets (updated as recommendations are added)
        recommended_in_ids: Set[int] = set()
        recommended_out_ids: Set[int] = set()

        # Pre-compute league intel lookups once (not per-iteration)
        safe_diff_map: Dict[int, object] = {}
        trending_ids: Set[int] = set()
        trending_map: Dict[int, object] = {}
        overweight_map: Dict[int, object] = {}
        if self.league_intel:
            safe_diff_map = {e.player_id: e for e in self.league_intel.safe_differentials}
            trending_ids = {e.player_id for e in self.league_intel.trending_hidden}
            trending_map = {e.player_id: e for e in self.league_intel.trending_hidden}
            overweight_map = {e.player_id: e for e in self.league_intel.league_overweight}

        # Score current squad
        current_squad = []
        for pid in current_squad_ids:
            player = self.fpl.get_player(pid)
            if player:
                current_squad.append(self.scorer.score_player(player))

        # Sort by: 1) availability (injured/suspended first), 2) overall_score (weakest first)
        # This ensures injured players are always prioritized for transfer out
        avail_priority = {"injured": 0, "suspended": 0, "doubt": 1, "fit": 2}
        current_squad.sort(
            key=lambda x: (avail_priority.get(x.availability, 2), x.overall_score)
        )

        # Force transfers from over-limit teams (e.g., 4 players from one team
        # due to mid-season transfers). FPL API rejects ALL transfers until
        # the squad is brought back to 3-per-team.
        over_limit = self._get_over_limit_teams(current_squad_ids)
        forced_out = []
        if over_limit:
            for tid, count in over_limit.items():
                excess = count - 3
                # Pick the weakest players from the over-limit team
                team_players = [sp for sp in current_squad if sp.player.team_id == tid]
                team_players.sort(key=lambda x: x.overall_score)
                forced_out.extend(team_players[:excess])

        # Build candidate list: forced transfers first, then injured/weak players
        forced_ids = {sp.player.id for sp in forced_out}
        remaining = [sp for sp in current_squad if sp.player.id not in forced_ids]
        # Exclude locked players from candidates (but forced transfers take precedence)
        if locked_ids:
            remaining = [sp for sp in remaining if sp.player.id not in locked_ids]
        candidates = forced_out + remaining[: limit + 3 - len(forced_out)]
        remaining_budget = budget

        for weak in candidates:
            if len(recommendations) >= limit:
                break

            # Skip if outgoing player already used (O(1) check)
            if weak.player.id in recommended_out_ids:
                continue

            position = weak.player.position
            max_price = weak.player.price + remaining_budget

            # Get top players in that position
            top_players = self.scorer.get_top_players(
                position=position, max_price=max_price, limit=30
            )

            for top in top_players:
                # Skip players already in squad
                if top.player.id in current_squad_ids:
                    continue

                # Skip if already recommended as an incoming player (O(1) check)
                if top.player.id in recommended_in_ids:
                    continue

                # Enforce FPL rules
                if self._would_violate_rules(
                    top.player.id, weak.player.id, current_squad_ids, recommendations
                ):
                    continue

                # Check budget
                price_diff = top.player.price - weak.player.price
                if price_diff > remaining_budget:
                    continue

                score_gain = top.overall_score - weak.overall_score

                # League adjustment: one capped protect-vs-gain nudge.
                # (Replaces five stacked differential boosts that could multiply to
                # ~2.3x and made the tool chase differentials almost every time.)
                if self.league_intel:
                    score_gain *= self._league_balance_multiplier(
                        top.player.id, weak.player.id, trending_ids
                    )

                # For hits (-4), require higher threshold
                transfer_number = len(recommendations) + 1
                is_hit = transfer_number > free_transfers
                min_gain = min_gain_hit if is_hit else min_gain_free

                if score_gain <= min_gain:
                    continue

                # Generate reason
                reasons = []
                if top.fixture_score > weak.fixture_score + 1:
                    reasons.append("better fixtures")
                if top.form_score > weak.form_score + 1:
                    reasons.append("better form")
                if top.xgi_score > weak.xgi_score + 1:
                    reasons.append("higher xGI")
                if weak.availability in ("injured", "suspended"):
                    reasons.append(f"{weak.player.web_name} {weak.availability}")
                role = ""
                if self.league_intel:
                    role, role_reason = self._league_role(top.player.id)
                    if role_reason:
                        reasons.append(role_reason)
                    out_cover = self.league_intel.cover_ownership.get(weak.player.id, 0)
                    if out_cover >= 0.5:
                        reasons.append(
                            f"note: {out_cover:.0%} of nearby rivals own {weak.player.web_name}"
                        )

                    # Global vs league reasons (using pre-computed maps)
                    if top.player.id in safe_diff_map:
                        e = safe_diff_map[top.player.id]
                        reasons.append(
                            f"EXPLOIT: world owns {e.global_ownership:.0f}%, league only {e.league_ownership:.0f}%"
                        )
                    if top.player.id in trending_map:
                        e = trending_map[top.player.id]
                        xfers = e.transfers_in_event
                        xfers_str = (
                            f"{xfers / 1000:.0f}k" if xfers >= 1000 else str(xfers)
                        )
                        reasons.append(
                            f"TRENDING: +{xfers_str} transfers, league asleep"
                        )
                    if weak.player.id in overweight_map:
                        e = overweight_map[weak.player.id]
                        reasons.append(
                            f"EXPLOIT: league over-indexes ({e.league_ownership:.0f}% vs {e.global_ownership:.0f}% global)"
                        )

                reason = ", ".join(reasons) if reasons else "overall upgrade"

                recommendations.append(
                    TransferRecommendation(
                        player_out=weak,
                        player_in=top,
                        score_gain=score_gain,
                        price_diff=price_diff,
                        reason=reason,
                        role=role,
                    )
                )
                recommended_in_ids.add(top.player.id)
                recommended_out_ids.add(weak.player.id)
                remaining_budget -= price_diff
                break

        recommendations.sort(key=lambda x: x.score_gain, reverse=True)

        # Label hits AFTER sorting: the best moves use the free transfers, anything
        # beyond them costs -4 and must clear the higher bar (min_gain_hit).
        # (Before, hits were assigned in discovery order, so a "-4 hit" could
        # sit at the top of the list above weaker free moves.)
        final: List[TransferRecommendation] = []
        for rec in recommendations:
            if len(final) >= free_transfers:
                if rec.score_gain <= min_gain_hit:
                    continue
                rec.is_hit = True
                rec.reason += f", -4 hit (worth +{rec.score_gain:.1f})"
            final.append(rec)
        return final[:limit]

    def _league_role(self, player_id: int) -> Tuple[str, str]:
        """Label an incoming player as GAIN or COVER for the mini-league race.

        GAIN : none of the managers just above you own him, so every point
               he scores closes the gap on them.
        COVER: at least half of the rivals near you (above and below) own him,
               so a haul from him can't cost you ground.
        """
        li = self.league_intel
        if not li:
            return "", ""
        cover = li.cover_ownership.get(player_id, 0)
        target = li.target_ownership.get(player_id, 0)
        n_near = len(li.targets) + len(li.threats)
        n_targets = len(li.targets)
        if cover >= 0.5:
            return "COVER", f"COVER: {round(cover * n_near)}/{n_near} nearby rivals own"
        if n_targets and target == 0:
            return "GAIN", f"GAIN: 0/{n_targets} managers above you own"
        return "", ""

    def _league_balance_multiplier(
        self, in_id: int, out_id: int, trending_ids: Set[int]
    ) -> float:
        """One capped nudge (roughly 0.85x-1.35x) that trades off chasing vs protecting.

        balance (0-1) comes from league spy: 0.5 means equal weight on both.
          gain part : bringing in someone the managers above you don't own
          cover part: bringing in someone nearby rivals own, so you can't fall behind
          sell cost : selling someone nearby rivals own exposes you if he hauls
        """
        li = self.league_intel
        b = li.balance
        gain_in = 1 - li.target_ownership.get(in_id, 0) if li.targets else 0
        cover_in = li.cover_ownership.get(in_id, 0)
        cover_out = li.cover_ownership.get(out_id, 0)
        mult = 1 + 0.30 * (b * gain_in + (1 - b) * cover_in) - 0.30 * (1 - b) * cover_out
        if in_id in trending_ids:
            mult += 0.05  # the wider game is moving to him: small tiebreak, not a driver
        return mult

    def get_general_transfer_suggestions(
        self, limit: int = 5
    ) -> List[TransferRecommendation]:
        """Get general transfer suggestions without knowing current squad"""
        recommendations = []

        positions = ["GKP", "DEF", "MID", "FWD"]

        for pos in positions:
            # Get top 5 and bottom 5 by ownership in that position
            players = self.fpl.get_players_by_position(pos)

            # High ownership (likely to have)
            high_ownership = sorted(
                players, key=lambda x: x.selected_by_percent, reverse=True
            )[:10]

            for ho_player in high_ownership:
                ho_scored = self.scorer.score_player(ho_player)

                # Skip if player is still good
                if ho_scored.overall_score > 5.5:
                    continue

                # Find better option
                top_players = self.scorer.get_top_players(
                    position=pos, max_price=ho_player.price + 1.0, limit=10
                )

                for top in top_players:
                    if top.player.id == ho_player.id:
                        continue

                    score_gain = top.overall_score - ho_scored.overall_score
                    if score_gain > 1.0:  # Significant upgrade
                        reasons = []
                        if top.fixture_score > ho_scored.fixture_score + 1:
                            reasons.append("better fixtures")
                        if top.form_score > ho_scored.form_score + 1:
                            reasons.append("better form")

                        recommendations.append(
                            TransferRecommendation(
                                player_out=ho_scored,
                                player_in=top,
                                score_gain=score_gain,
                                price_diff=top.player.price - ho_player.price,
                                reason=", ".join(reasons) or "overall upgrade",
                            )
                        )
                        break

        recommendations.sort(key=lambda x: x.score_gain, reverse=True)
        return recommendations[:limit]

    def _resolve_captain_mode(self) -> str:
        """Determine the effective captain differential mode based on config and league gap.

        Returns one of: "aggressive", "balanced", "safe", "off"
        """
        mode_setting = getattr(config, "CAPTAIN_DIFFERENTIAL_MODE", "auto")

        if mode_setting == "off":
            return "off"

        if mode_setting in ("aggressive", "balanced", "safe"):
            return mode_setting

        # Auto mode with league data: the protect-vs-gain balance rule
        # (see _apply_captain_balance). The old gap-to-leader modes below are
        # still available by setting CAPTAIN_DIFFERENTIAL_MODE explicitly.
        if mode_setting == "auto" and self.league_intel:
            return "balance"

        # Legacy auto behaviour: adapt based on points gap to leader
        if mode_setting == "legacy_auto" and self.league_intel:
            gap = self.league_intel.points_to_leader
            if gap > 100:
                return "aggressive"
            elif gap >= 50:
                return "balanced"
            else:
                return "safe"

        # No league intel available — fall back to safe
        return "safe"

    def get_captain_picks(
        self, squad_ids: Optional[List[int]] = None, limit: int = 3
    ) -> List[CaptainPick]:
        """Get captain recommendations using xGI (backtest winner) or ep_next anchor"""
        if squad_ids:
            players = [self.fpl.get_player(pid) for pid in squad_ids]
            players = [p for p in players if p]
        else:
            top = self.scorer.get_top_players(limit=20)
            players = [sp.player for sp in top]

        current_gw = self.fpl.get_current_gameweek()
        captain_picks = []
        use_xgi = getattr(config, "CAPTAIN_USE_XGI", False)

        # Resolve differential captaincy mode
        captain_mode = self._resolve_captain_mode()
        mode_multipliers = getattr(config, "CAPTAIN_MODE_MULTIPLIERS", {}).get(
            captain_mode, {}
        )

        # Log active mode
        if self.league_intel and captain_mode != "off":
            gap = self.league_intel.points_to_leader
            mode_setting = getattr(config, "CAPTAIN_DIFFERENTIAL_MODE", "auto")
            if captain_mode == "balance":
                li = self.league_intel
                print(
                    f"   Captain mode: BALANCE ({li.balance:.0%} chase / "
                    f"{1 - li.balance:.0%} protect)"
                )
            elif mode_setting == "auto":
                print(
                    f"   Captain mode: {captain_mode.upper()} "
                    f"(auto — {gap} pts behind leader)"
                )
            else:
                print(f"   Captain mode: {captain_mode.upper()} (manual override)")
        elif captain_mode == "off":
            print("   Captain mode: OFF (no league adjustments)")

        # Pre-compute league intel lookups once (not per-player)
        safe_diff_ids: Set[int] = set()
        safe_diff_map: Dict[int, object] = {}
        trending_ids: Set[int] = set()
        trending_map: Dict[int, object] = {}
        num_rivals = 0
        if self.league_intel:
            safe_diff_ids = {e.player_id for e in self.league_intel.safe_differentials}
            safe_diff_map = {e.player_id: e for e in self.league_intel.safe_differentials}
            trending_ids = {e.player_id for e in self.league_intel.trending_hidden}
            trending_map = {e.player_id: e for e in self.league_intel.trending_hidden}
            num_rivals = len(self.league_intel.rivals)

        for player in players:
            sp = self.scorer.score_player(player)

            if sp.availability in ("injured", "suspended"):
                continue

            fixture_run = self.fixtures.get_fixture_run(player.team_id)
            # The armband only lasts one gameweek, so judge it on that gameweek's
            # fixture(s) alone. Previously this averaged the next 5 GWs and always
            # displayed two opponents ("IPS(H) + LIV(A)"), which looked like a
            # double gameweek even when it wasn't.
            planning_gw = self.fpl.get_planning_gameweek()
            gw_fixtures = [fx for fx in fixture_run.fixtures if fx[0] == planning_gw]
            if not gw_fixtures:
                continue  # blank gameweek: can't score as captain
            gw_avg_difficulty = sum(fx[2] for fx in gw_fixtures) / len(gw_fixtures)
            is_double = len(gw_fixtures) >= 2

            # BACKTEST PROVEN: xGI beats ep_next for captaincy (7.3 vs 7.1 pts/week)
            if use_xgi:
                # xGI-based captain selection
                xgi = player.expected_goal_involvements or 0
                minutes = player.minutes or 1
                xgi_per_90 = (xgi / minutes) * 90 if minutes > 0 else 0
                # Scale xGI to expected points (roughly 5-6 pts per xGI)
                base_exp = xgi_per_90 * 5.5 + player.form * 0.5
            elif player.ep_next > 0:
                base_exp = player.ep_next
            else:
                base_exp = player.form * 1.5  # Fallback

            # Fixture quality multiplier
            fixture_mult = (5 - gw_avg_difficulty) / 4 + 0.5  # 0.5-1.25x

            # Position bonus
            pos_mult = {"GKP": 0.7, "DEF": 0.9, "MID": 1.0, "FWD": 1.1}.get(
                player.position, 1.0
            )

            # Ceiling analysis: dreamteam frequency indicates explosive potential
            if current_gw > 0 and player.dreamteam_count > 0:
                explosive_rate = player.dreamteam_count / current_gw
                # 0-30% bonus for explosive players
                ceiling_bonus = 1.0 + min(0.3, explosive_rate * 3.0)
            else:
                ceiling_bonus = 1.0

            # Quality-weighted DGW: scale by fixture quality instead of flat 1.8x
            # Only when THIS gameweek is a double (a double 3 weeks away doesn't help now)
            if is_double:
                # Easy double (avg diff ~2) → 1.9x, hard double (avg diff ~4) → 1.5x
                dgw_mult = 2.1 - gw_avg_difficulty * 0.15
                dgw_mult = max(1.5, min(1.9, dgw_mult))
                base_exp *= dgw_mult

            expected_pts = base_exp * fixture_mult * pos_mult * ceiling_bonus

            # Probability-based doubt penalty using availability multiplier
            if sp.availability == "doubt":
                expected_pts *= sp.availability_multiplier

            # League spy adjustments using mode-dependent multipliers
            if (
                self.league_intel
                and captain_mode not in ("off", "balance")
                and mode_multipliers
            ):
                if player.id in self.league_intel.captain_fades:
                    expected_pts *= mode_multipliers.get("fade", 0.85)
                elif player.id in self.league_intel.captain_targets:
                    expected_pts *= mode_multipliers.get("target", 1.15)

                # Global vs league captain boost
                if player.id in safe_diff_ids:
                    captain_count = self.league_intel.league_captains.get(player.id, 0)
                    if captain_count <= 1:
                        expected_pts *= mode_multipliers.get("safe_diff", 1.30)
                    else:
                        expected_pts *= mode_multipliers.get("target", 1.15)

                # Trending hidden as captain = bold but world-validated move
                if player.id in trending_ids:
                    captain_count = self.league_intel.league_captains.get(player.id, 0)
                    if captain_count == 0:
                        expected_pts *= mode_multipliers.get("trending", 1.25)

                # Ceiling bonus in aggressive mode: explosive players rivals don't captain
                ceiling_mult = mode_multipliers.get("ceiling", 1.0)
                if (
                    ceiling_mult > 1.0
                    and current_gw > 0
                    and player.dreamteam_count >= 3
                    and player.id not in self.league_intel.captain_fades
                ):
                    expected_pts *= ceiling_mult

            # Generate fixture info
            # Show only this gameweek's opponent(s), with FPL difficulty (1 easy - 5 hard)
            fixtures_str = " + ".join(f"{opp} [{diff}]" for _, opp, diff, _ in gw_fixtures)

            # Generate reason with richer detail
            reasons = []
            if player.ep_next > 0:
                reasons.append(f"FPL predicts {player.ep_next:.1f} pts")
            if player.form >= 6:
                reasons.append("excellent form")
            elif player.form >= 4:
                reasons.append("good form")

            if current_gw > 0 and player.dreamteam_count >= 3:
                reasons.append(f"explosive ({player.dreamteam_count} dreamteams)")

            if gw_avg_difficulty <= 2.5:
                reasons.append("easy fixture")
            elif gw_avg_difficulty >= 4:
                reasons.append("tough fixture")
            if is_double:
                reasons.append("DOUBLE GW")

            if self.league_intel and captain_mode not in ("off", "balance"):
                cap_count = self.league_intel.league_captains.get(player.id, 0)
                if player.id in self.league_intel.captain_fades:
                    reasons.append(f"fade: {cap_count}/{num_rivals} rivals captaining")
                elif player.id in self.league_intel.captain_targets:
                    reasons.append(
                        f"differential captain ({cap_count}/{num_rivals} rivals)"
                    )

                if player.id in safe_diff_map:
                    e = safe_diff_map[player.id]
                    reasons.append(
                        f"EXPLOIT: world owns {e.global_ownership:.0f}%, league only {e.league_ownership:.0f}%"
                    )
                if player.id in trending_map:
                    e = trending_map[player.id]
                    xfers = e.transfers_in_event
                    xfers_str = f"{xfers / 1000:.0f}k" if xfers >= 1000 else str(xfers)
                    reasons.append(f"TRENDING: +{xfers_str} transfers, league asleep")
            elif captain_mode == "balance":
                pass  # SHIELD/SWORD labels added in _apply_captain_balance
            elif player.selected_by_percent > 30:
                reasons.append("safe pick")
            elif player.selected_by_percent < 10:
                reasons.append("differential")

            captain_picks.append(
                CaptainPick(
                    player=sp,
                    expected_points=expected_pts,
                    reason=", ".join(reasons) or "solid option",
                    fixture_info=fixtures_str,
                    mode=captain_mode,
                )
            )

        if captain_mode == "balance":
            return self._apply_captain_balance(captain_picks)[:limit]
        captain_picks.sort(key=lambda x: x.expected_points, reverse=True)
        return captain_picks[:limit]

    def _apply_captain_balance(self, picks: List[CaptainPick]) -> List[CaptainPick]:
        """Rank captains with the shield-first rule from the strategy playbook.

        SHIELD: half or more of the nearby rivals own him. If he hauls, they get
                points too, so captaining him stops you losing ground.
        SWORD : none of the managers above you own him. A haul is pure gain on
                them, but a blank while their players score costs you.
        A sword only outranks a shield if its expected points beat the shield's
        by margin = CAPTAIN_SWORD_MARGIN x (1 - balance), about 15% at 50/50.
        expected_points itself is left untouched so the numbers stay honest.
        """
        li = self.league_intel
        n_near = len(li.targets) + len(li.threats)
        margin = getattr(config, "CAPTAIN_SWORD_MARGIN", 0.30) * (1 - li.balance)
        for cp in picks:
            pid = cp.player.player.id
            cover = li.cover_ownership.get(pid, 0)
            target = li.target_ownership.get(pid, 0)
            caps = li.league_captains.get(pid, 0)
            if cover >= 0.5:
                cp.role = "SHIELD"
                cp.reason += (
                    f", SHIELD: {round(cover * n_near)}/{n_near} nearby rivals own"
                    f" ({caps} captained him last GW)"
                )
            elif li.targets and target == 0:
                cp.role = "SWORD"
                cp.reason += (
                    f", SWORD: 0/{len(li.targets)} managers above own"
                    f" (needs +{margin:.0%} over the shield)"
                )

        def rank_key(cp: CaptainPick) -> float:
            if cp.role == "SWORD":
                return cp.expected_points / (1 + margin)
            return cp.expected_points

        return sorted(picks, key=rank_key, reverse=True)

    def get_full_recommendations(
        self,
        squad_ids: Optional[List[int]] = None,
        available_chips: Optional[List[str]] = None,
        free_transfers: int = 1,
        bank: float = 0.0,
    ) -> FullRecommendation:
        """Generate comprehensive recommendations"""
        planning_gw = self.fpl.get_planning_gameweek()

        # Injury alerts
        injury_alerts = self.get_injury_alerts(squad_ids)

        # Transfer recommendations: show at least one more than the free ones,
        # so you can see whether a -4 hit would be worth it
        if squad_ids:
            transfers = self.get_transfer_recommendations(
                squad_ids,
                budget=bank,
                free_transfers=free_transfers,
                limit=max(config.TOP_TRANSFERS, free_transfers + 1),
                min_gain_hit=getattr(config, "AUTO_MIN_SCORE_GAIN_HIT", 1.5),
            )
        else:
            transfers = self.get_general_transfer_suggestions()

        # Captain picks
        captain_picks = self.get_captain_picks(squad_ids)

        # Differentials
        differentials = self.differentials.find_differentials_by_position(
            limit_per_position=config.TOP_DIFFERENTIALS
        )

        # Chip strategy
        chip_strategy = self.chips.get_chip_strategy(available_chips)

        # Fixture summary
        best_fixtures = self.fixtures.get_best_fixtures(5)
        fixture_lines = ["BEST FIXTURES NEXT 5 GWs:"]
        for run in best_fixtures:
            fixture_lines.append(f"   {self.fixtures.format_fixture_run(run)}")
        fixture_summary = "\n".join(fixture_lines)

        return FullRecommendation(
            free_transfers=free_transfers,
            bank=bank,
            squad_ids=list(squad_ids or []),
            gameweek=planning_gw,
            injury_alerts=injury_alerts,
            transfers=transfers,
            captain_picks=captain_picks,
            differentials=differentials,
            chip_strategy=chip_strategy,
            fixture_summary=fixture_summary,
        )

    def get_transfer_plans(
        self,
        current_squad_ids: List[int],
        budget: float = 0.0,
        free_transfers: int = 1,
        max_hits: int = 1,
        min_gain_free: float = 0.5,
        min_gain_hit: float = 1.5,
        risk_level: str = "balanced",
        locked_ids: Optional[Set[int]] = None,
    ) -> List[TransferPlan]:
        """Generate 3 transfer plans: conservative, balanced, aggressive"""
        # Risk multipliers for thresholds
        risk_mult = {"conservative": 1.5, "balanced": 1.0, "aggressive": 0.5}.get(
            risk_level, 1.0
        )

        plans = []

        # Plan A: Conservative — only free transfers, no hits
        conservative = self.get_transfer_recommendations(
            current_squad_ids,
            budget=budget,
            free_transfers=free_transfers,
            limit=free_transfers,
            min_gain_free=min_gain_free * risk_mult,
            min_gain_hit=999,  # effectively disallow hits
            locked_ids=locked_ids,
        )
        cons_gain = sum(t.score_gain for t in conservative)
        plans.append(
            TransferPlan(
                label="conservative",
                display_label="A: CONSERVATIVE",
                transfers=conservative,
                total_score_gain=cons_gain,
                hit_cost=0,
                is_recommended=False,
            )
        )

        # Plan B: Balanced — free + up to max_hits
        balanced_limit = free_transfers + max_hits
        balanced = self.get_transfer_recommendations(
            current_squad_ids,
            budget=budget,
            free_transfers=free_transfers,
            limit=balanced_limit,
            min_gain_free=min_gain_free * risk_mult,
            min_gain_hit=min_gain_hit * risk_mult,
            locked_ids=locked_ids,
        )
        bal_hits = max(0, len(balanced) - free_transfers)
        bal_gain = sum(t.score_gain for t in balanced)
        plans.append(
            TransferPlan(
                label="balanced",
                display_label="B: BALANCED",
                transfers=balanced,
                total_score_gain=bal_gain,
                hit_cost=bal_hits * -4,
                is_recommended=True,
            )
        )

        # Plan C: Aggressive — more transfers, lower thresholds
        agg_limit = free_transfers + max(max_hits, 2)
        agg_mult = risk_mult * 0.5  # even lower thresholds
        aggressive = self.get_transfer_recommendations(
            current_squad_ids,
            budget=budget,
            free_transfers=free_transfers,
            limit=agg_limit,
            min_gain_free=min_gain_free * agg_mult,
            min_gain_hit=min_gain_hit * agg_mult,
            locked_ids=locked_ids,
        )
        agg_hits = max(0, len(aggressive) - free_transfers)
        agg_gain = sum(t.score_gain for t in aggressive)
        plans.append(
            TransferPlan(
                label="aggressive",
                display_label="C: AGGRESSIVE",
                transfers=aggressive,
                total_score_gain=agg_gain,
                hit_cost=agg_hits * -4,
                is_recommended=False,
            )
        )

        return plans

    def find_player_by_name(self, query: str) -> Optional[Player]:
        """Find a player by case-insensitive name substring match.
        Prefers exact match on web_name, then shortest substring match."""
        query_lower = query.lower().strip()
        if not query_lower:
            return None

        # Exact match first
        for p in self.fpl.get_all_players():
            if p.web_name.lower() == query_lower:
                return p

        # Substring matches — prefer shortest web_name (most specific)
        matches = []
        for p in self.fpl.get_all_players():
            if query_lower in p.web_name.lower():
                matches.append(p)

        if matches:
            matches.sort(key=lambda p: len(p.web_name))
            return matches[0]

        return None

    def get_free_hit_squad(
        self,
        current_squad_ids: List[int],
        total_budget: float = 100.0,
    ) -> Tuple[List[ScoredPlayer], List[TransferRecommendation]]:
        """Build an optimal 15-player Free Hit squad from scratch.

        Uses a greedy algorithm: score all players, sort by overall_score,
        and greedily pick the best available respecting position limits,
        3-per-team rule, and total budget.

        Returns (new_squad, transfers_needed) where transfers_needed only
        includes players that differ from current_squad_ids.
        """
        pos_limits = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}

        # Gather top candidates per position
        candidates_by_pos: Dict[str, List[ScoredPlayer]] = {}
        all_candidates: List[ScoredPlayer] = []
        for pos in pos_limits:
            candidates = self.scorer.get_top_players(
                position=pos, limit=50, exclude_unavailable=True
            )
            candidates_by_pos[pos] = candidates
            all_candidates.extend(candidates)

        # Sort by overall score descending
        all_candidates.sort(key=lambda sp: sp.overall_score, reverse=True)

        # Greedy selection
        selected: List[ScoredPlayer] = []
        selected_ids: set = set()
        pos_counts: Dict[str, int] = {pos: 0 for pos in pos_limits}
        team_counts: Dict[int, int] = {}
        remaining_budget = total_budget
        total_slots = 15

        def _calc_reserved() -> float:
            """Calculate minimum budget to fill remaining unfilled slots,
            using the cheapest non-selected candidates per position."""
            reserved = 0.0
            for p, limit in pos_limits.items():
                need = limit - pos_counts[p]
                if need <= 0:
                    continue
                # Get prices of non-selected candidates in this position
                avail_prices = sorted(
                    sp.player.price
                    for sp in candidates_by_pos[p]
                    if sp.player.id not in selected_ids
                )
                # Sum the cheapest `need` prices
                for i in range(min(need, len(avail_prices))):
                    reserved += avail_prices[i]
                # If not enough candidates, use a high fallback
                if len(avail_prices) < need:
                    reserved += (need - len(avail_prices)) * 5.0
            return reserved

        for sp in all_candidates:
            if len(selected) >= total_slots:
                break

            pos = sp.player.position
            tid = sp.player.team_id
            price = sp.player.price

            # Skip if position full
            if pos_counts[pos] >= pos_limits[pos]:
                continue

            # Skip if 3-per-team limit reached
            if team_counts.get(tid, 0) >= 3:
                continue

            # Check: after picking this player, can we still fill remaining slots?
            # Temporarily add to selected to get accurate reservation
            selected_ids.add(sp.player.id)
            pos_counts[pos] += 1
            reserved = _calc_reserved()
            pos_counts[pos] -= 1
            selected_ids.discard(sp.player.id)

            if price + reserved > remaining_budget:
                continue

            # Select this player
            selected.append(sp)
            selected_ids.add(sp.player.id)
            pos_counts[pos] += 1
            team_counts[tid] = team_counts.get(tid, 0) + 1
            remaining_budget -= price

        # Fallback: fill any remaining positions with cheapest available players
        if len(selected) < total_slots:
            for pos in pos_limits:
                if pos_counts[pos] >= pos_limits[pos]:
                    continue
                cheap = sorted(candidates_by_pos[pos], key=lambda sp: sp.player.price)
                for sp in cheap:
                    if pos_counts[pos] >= pos_limits[pos]:
                        break
                    if sp.player.id in selected_ids:
                        continue
                    if team_counts.get(sp.player.team_id, 0) >= 3:
                        continue
                    if sp.player.price > remaining_budget:
                        continue
                    selected.append(sp)
                    selected_ids.add(sp.player.id)
                    pos_counts[pos] += 1
                    team_counts[sp.player.team_id] = (
                        team_counts.get(sp.player.team_id, 0) + 1
                    )
                    remaining_budget -= sp.player.price

        # Build transfer list: pair current squad out → new squad in by position
        current_set = set(current_squad_ids)
        new_set = {sp.player.id for sp in selected}

        # Players going out (in current but not in new)
        outs = []
        for pid in current_squad_ids:
            if pid not in new_set:
                player = self.fpl.get_player(pid)
                if player:
                    outs.append(self.scorer.score_player(player))

        # Players coming in (in new but not in current)
        ins = []
        for sp in selected:
            if sp.player.id not in current_set:
                ins.append(sp)

        # Pair by position
        transfers: List[TransferRecommendation] = []
        ins_by_pos: Dict[str, List[ScoredPlayer]] = {}
        for sp in ins:
            ins_by_pos.setdefault(sp.player.position, []).append(sp)

        outs_by_pos: Dict[str, List[ScoredPlayer]] = {}
        for sp in outs:
            outs_by_pos.setdefault(sp.player.position, []).append(sp)

        for pos in pos_limits:
            pos_ins = ins_by_pos.get(pos, [])
            pos_outs = outs_by_pos.get(pos, [])
            # Sort outs worst-first, ins best-first
            pos_outs.sort(key=lambda sp: sp.overall_score)
            pos_ins.sort(key=lambda sp: sp.overall_score, reverse=True)

            for out_sp, in_sp in zip(pos_outs, pos_ins):
                gain = in_sp.overall_score - out_sp.overall_score
                price_diff = in_sp.player.price - out_sp.player.price
                transfers.append(
                    TransferRecommendation(
                        player_out=out_sp,
                        player_in=in_sp,
                        score_gain=gain,
                        price_diff=price_diff,
                        reason="free hit rebuild",
                    )
                )

        transfers.sort(key=lambda t: t.score_gain, reverse=True)
        return selected, transfers

    def format_free_hit_squad(
        self,
        squad: List[ScoredPlayer],
        transfers: List[TransferRecommendation],
        total_budget: float,
    ) -> str:
        """Format a Free Hit squad for terminal display."""
        pos_order = ["GKP", "DEF", "MID", "FWD"]
        by_pos: Dict[str, List[ScoredPlayer]] = {p: [] for p in pos_order}
        for sp in squad:
            by_pos[sp.player.position].append(sp)

        squad_cost = sum(sp.player.price for sp in squad)
        remaining = total_budget - squad_cost

        lines = ["\n   FREE HIT SQUAD"]
        lines.append("   " + "-" * 50)

        for pos in pos_order:
            players = sorted(by_pos[pos], key=lambda sp: sp.overall_score, reverse=True)
            lines.append(f"\n   {pos}:")
            for sp in players:
                p = sp.player
                fixture_run = self.fixtures.get_fixture_run(p.team_id)
                next_fix = fixture_run.fixtures[0][1] if fixture_run.fixtures else "?"
                lines.append(
                    f"      {p.web_name:15} ({p.team:3}) "
                    f"£{p.price}m | Score: {sp.overall_score:.1f} | "
                    f"Form: {p.form} | Next: {next_fix}"
                )

        lines.append(
            f"\n   Squad cost: £{squad_cost:.1f}m | Remaining: £{remaining:.1f}m"
        )

        if transfers:
            lines.append(f"\n   Transfers needed ({len(transfers)}):")
            for tr in transfers:
                out_p = tr.player_out.player
                in_p = tr.player_in.player
                lines.append(
                    f"      {out_p.web_name} ({out_p.team}) -> "
                    f"{in_p.web_name} ({in_p.team}) [{tr.score_gain:+.1f}]"
                )

        return "\n".join(lines)

    def format_transfer_plans(self, plans: List[TransferPlan]) -> str:
        """Format transfer plans for terminal display"""
        lines = []
        for plan in plans:
            rec_tag = " (RECOMMENDED)" if plan.is_recommended else ""
            lines.append(f"\n   --- {plan.display_label}{rec_tag} ---")
            if not plan.transfers:
                lines.append("   No transfers")
            else:
                for i, tr in enumerate(plan.transfers, 1):
                    out_p = tr.player_out.player
                    out_sp = tr.player_out
                    in_p = tr.player_in.player
                    price_str = (
                        f"+{tr.price_diff:.1f}m"
                        if tr.price_diff > 0
                        else f"{tr.price_diff:.1f}m"
                    )
                    # Add injury indicator for player going out
                    injury_tag = ""
                    if out_sp.availability == "injured":
                        injury_tag = " ❌OUT"
                    elif out_sp.availability == "suspended":
                        injury_tag = " 🚫SUSP"
                    elif out_sp.availability == "doubt":
                        if out_p.chance_of_playing is not None:
                            injury_tag = f" ⚠️{out_p.chance_of_playing}%"
                        else:
                            injury_tag = " ⚠️DOUBT"

                    lines.append(
                        f"   {i}. {out_p.web_name}{injury_tag} ({out_p.team}) -> "
                        f"{in_p.web_name} ({in_p.team})  "
                        f"[{price_str} | +{tr.score_gain:.1f}]"
                    )
                    lines.append(f"      {tr.reason}")
            hit_str = f" ({plan.hit_cost} pts)" if plan.hit_cost < 0 else " (free)"
            lines.append(f"   Total: +{plan.total_score_gain:.1f} score gain{hit_str}")
        return "\n".join(lines)

    def _format_balance_check(self, rec: FullRecommendation) -> List[str]:
        """Summarise how the free transfers split between chasing and protecting,
        and list the players nearby rivals own that you don't (your exposure)."""
        li = self.league_intel
        if not li or not (li.targets or li.threats):
            return []
        lines = [""]
        free = [t for t in rec.transfers if not t.is_hit]
        n_gain = sum(1 for t in free if t.role == "GAIN")
        n_cover = sum(1 for t in free if t.role == "COVER")
        above = ", ".join(
            f"{r.team_name} (+{r.total_points - li.your_points})" for r in li.targets
        ) or "none"
        below = ", ".join(
            f"{r.team_name} (-{li.your_points - r.total_points})" for r in li.threats
        ) or "none"
        lines.append(
            f"   ⚖️  BALANCE: {li.balance:.0%} chase / {1 - li.balance:.0%} protect"
        )
        lines.append(f"      Chasing: {above}")
        lines.append(f"      Holding off: {below}")
        lines.append(
            f"      Free moves above: {n_gain} GAIN, {n_cover} COVER, "
            f"{len(free) - n_gain - n_cover} neutral"
        )
        # Exposure: players at least half the nearby rivals own that you won't
        # own once the free moves are made
        squad = set(rec.squad_ids) - {t.player_out.player.id for t in free}
        squad |= {t.player_in.player.id for t in free}
        exposure = []
        for pid, share in li.cover_ownership.items():
            if share >= 0.5 and pid not in squad:
                p = self.fpl.get_player(pid)
                if p:
                    exposure.append((share, p))
        exposure.sort(key=lambda x: (-x[0], -x[1].form))
        if exposure:
            n_near = len(li.targets) + len(li.threats)
            lines.append(
                "      Exposure (nearby rivals own, you won't after these moves):"
            )
            for share, p in exposure[:6]:
                lines.append(
                    f"         {p.web_name} ({p.team}) {round(share * n_near)}/{n_near}"
                    f" | form {p.form} | £{p.price}m"
                )
        return lines

    def format_full_recommendations(self, rec: FullRecommendation) -> str:
        """Format full recommendations for display"""
        lines = [
            "",
            "=" * 60,
            f"  FPL COMEBACK ASSISTANT - GW{rec.gameweek} RECOMMENDATIONS",
            "=" * 60,
            "",
        ]

        # Injury Alerts
        lines.append("📋 INJURY/AVAILABILITY ALERTS")
        lines.append("-" * 40)
        if rec.injury_alerts:
            for name, status, details in rec.injury_alerts[:10]:
                lines.append(f"   {name}: {details[:50]}")
        else:
            lines.append("   ✓ No major injury concerns")
        lines.append("")

        # Transfer Recommendations
        lines.append(
            f"🔄 TRANSFER RECOMMENDATIONS  ({rec.free_transfers} free transfer"
            f"{'s' if rec.free_transfers != 1 else ''}, £{rec.bank:.1f}m in the bank)"
        )
        lines.append("-" * 40)
        if rec.transfers:
            for i, tr in enumerate(rec.transfers, 1):
                out_p = tr.player_out.player
                in_p = tr.player_in.player
                price_str = (
                    f"+£{tr.price_diff:.1f}m"
                    if tr.price_diff > 0
                    else f"£{tr.price_diff:.1f}m"
                )
                tag = f" [{tr.role}]" if tr.role else ""
                cost = " (-4)" if tr.is_hit else " (free)"
                lines.append(
                    f"   {i}. OUT: {out_p.web_name} ({out_p.team}) → "
                    f"IN: {in_p.web_name} ({in_p.team}){tag}{cost}"
                )
                lines.append(
                    f"      {price_str} | +{tr.score_gain:.1f} score | {tr.reason}"
                )
        else:
            lines.append("   No clear transfer targets")
        lines.extend(self._format_balance_check(rec))
        lines.append("")

        # Captain Picks
        captain_mode = rec.captain_picks[0].mode if rec.captain_picks else ""
        mode_label = ""
        if captain_mode and captain_mode != "off":
            mode_label = f" [{captain_mode.upper()} MODE]"
        lines.append(f"👑 CAPTAIN PICKS{mode_label}")
        lines.append("-" * 40)
        for i, cp in enumerate(rec.captain_picks, 1):
            p = cp.player.player
            avail = (
                "" if cp.player.availability == "fit" else f" ⚠️{cp.player.availability}"
            )
            tag = f" [{cp.role}]" if cp.role else ""
            lines.append(
                f"   {i}. {p.web_name} ({p.team}) - {cp.expected_points:.1f} exp pts{tag}{avail}"
            )
            lines.append(f"      vs {cp.fixture_info} | {cp.reason}")
        lines.append("")

        # Differentials
        lines.append("🎯 DIFFERENTIAL PICKS (Low Ownership, High Potential)")
        lines.append("-" * 40)
        for pos in ["MID", "FWD", "DEF", "GKP"]:
            diffs = rec.differentials.get(pos, [])[:2]
            if diffs:
                lines.append(f"   {pos}:")
                for diff in diffs:
                    p = diff.scored_player.player
                    lines.append(
                        f"      • {p.web_name} ({p.team}) £{p.price}m - "
                        f"{diff.ownership:.1f}% owned"
                    )
                    lines.append(f"        {diff.upside_reason}")
        lines.append("")

        # Chip Strategy (condensed)
        lines.append("🃏 CHIP STRATEGY")
        lines.append("-" * 40)
        if not rec.chip_strategy.recommendations:
            lines.append("   All chips used — no recommendations.")
        else:
            for chip_rec in rec.chip_strategy.recommendations:
                priority_icon = {1: "🔥", 2: "📅", 3: "💤"}.get(
                    chip_rec.priority, "?"
                )
                gw_str = (
                    f"GW{chip_rec.recommended_gw}"
                    if chip_rec.recommended_gw
                    else "Hold"
                )
                lines.append(
                    f"   {priority_icon} {chip_rec.chip.value.upper()}: {gw_str}"
                )
                lines.append(f"      {chip_rec.reason}")
        lines.append("")

        # Fixture Summary
        lines.append("📅 FIXTURE TICKER")
        lines.append("-" * 40)
        best = self.fixtures.get_best_fixtures(5)
        for run in best:
            fixtures_str = " ".join(f"{opp}" for _, opp, _, _ in run.fixtures[:5])
            lines.append(f"   {run.team_name[:12]:12} {fixtures_str}")
        lines.append("")

        # League Intel
        if self.league_intel:
            lines.append("🕵️ LEAGUE INTEL")
            lines.append("-" * 40)
            lines.append(
                f"   {self.league_intel.league_name} | "
                f"Rank: {self.league_intel.your_rank}/{self.league_intel.total_managers} | "
                f"{self.league_intel.points_to_leader} pts behind leader"
            )

            # Captain advice
            num_rivals = len(self.league_intel.rivals)
            if self.league_intel.captain_fades:
                fade_names = []
                for pid in self.league_intel.captain_fades:
                    p = self.fpl.get_player(pid)
                    if p:
                        count = self.league_intel.league_captains.get(pid, 0)
                        fade_names.append(f"{p.web_name} ({count}/{num_rivals})")
                if fade_names:
                    lines.append(f"   Captain FADE: {', '.join(fade_names)}")

            if self.league_intel.captain_targets:
                target_names = []
                for pid in self.league_intel.captain_targets[:3]:
                    p = self.fpl.get_player(pid)
                    if p:
                        count = self.league_intel.league_captains.get(pid, 0)
                        target_names.append(f"{p.web_name} ({count}/{num_rivals})")
                if target_names:
                    lines.append(f"   Captain TARGET: {', '.join(target_names)}")

            # Top league differentials
            if self.league_intel.differential_vs_league:
                diff_entries = []
                for pid in self.league_intel.differential_vs_league[:5]:
                    p = self.fpl.get_player(pid)
                    if p:
                        pct = self.league_intel.league_ownership.get(pid, 0)
                        diff_entries.append((p, pct))
                diff_entries.sort(key=lambda x: x[0].form, reverse=True)
                if diff_entries:
                    lines.append("   League differentials:")
                    for p, pct in diff_entries[:3]:
                        lines.append(
                            f"      {p.web_name} ({p.team}) form:{p.form} - {pct:.0f}% of rivals"
                        )
            lines.append("")

        # Global vs League Exploitation
        if self.league_intel and (
            self.league_intel.safe_differentials
            or self.league_intel.league_overweight
            or self.league_intel.trending_hidden
        ):
            lines.append("🌍 GLOBAL vs LEAGUE EXPLOITATION")
            lines.append("-" * 40)

            if self.league_intel.safe_differentials:
                lines.append("   SAFE DIFFERENTIALS (world owns, your league doesn't):")
                for entry in self.league_intel.safe_differentials[:4]:
                    lines.append(
                        f"      {entry.web_name:15} ({entry.team}) "
                        f"Global: {entry.global_ownership:.0f}% | League: {entry.league_ownership:.0f}% | "
                        f"Form: {entry.form}"
                    )

            if self.league_intel.league_overweight:
                lines.append("   RIVALS OVER-INDEXING (league owns, world doesn't):")
                for entry in self.league_intel.league_overweight[:4]:
                    lines.append(
                        f"      {entry.web_name:15} ({entry.team}) "
                        f"League: {entry.league_ownership:.0f}% | Global: {entry.global_ownership:.0f}% | "
                        f"Form: {entry.form}"
                    )

            if self.league_intel.trending_hidden:
                lines.append(
                    "   TRENDING HIDDEN GEMS (world moving to, nobody owns yet):"
                )
                for entry in self.league_intel.trending_hidden[:4]:
                    xfers = entry.transfers_in_event
                    xfers_str = f"{xfers / 1000:.0f}k" if xfers >= 1000 else str(xfers)
                    lines.append(
                        f"      {entry.web_name:15} ({entry.team}) "
                        f"+{xfers_str} transfers | {entry.global_ownership:.0f}% owned | "
                        f"Form: {entry.form}"
                    )

            lines.append("")

        # Comeback Tips
        lines.append("💡 COMEBACK TIPS")
        lines.append("-" * 40)
        lines.append("   • Target differentials - you need to gain ground!")
        lines.append("   • Don't follow the template - be bold with picks")
        lines.append("   • Save chips for DGWs - maximum point potential")
        lines.append("   • Captain ceiling > floor - pick explosive options")
        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)

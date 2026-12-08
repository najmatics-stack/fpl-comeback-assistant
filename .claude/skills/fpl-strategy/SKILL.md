---
name: fpl-strategy
description: FPL season strategy playbook for FC zbeeb (Najm Khamis) - weekly review workflow, captaincy rules, club/manager-context and intra-squad matchup checks, the Free Hit model, and season learnings. Load this before any gameweek deadline decision, transfer discussion, or post-GW debrief in this project.
metadata:
  type: project-playbook
  season: "2026-27"
---

# FPL Strategy Playbook — FC zbeeb, 2026-27 Season

## Season goal
**Top 3** in the "Gabriel missed the penalty" mini-league (league ID `1297714`, 11 managers). Last season we climbed from 10th to 6th (2,020 pts, +15.7 avg/GW from GW25 onward once this collaboration started). This season the bar is higher — top 3 means closing the gap on a strong incumbent leader faster than pure "comeback" mode allowed last year, not just steady climbing.

**Current status:** GW3 (post-Wildcard) — GW1: 50 pts (7/11), GW2: 66 pts (9/11, real gap to leader widened to 65 after a rival's no-chip 96-point week). Wildcard #1 played for GW3 (window GW2-19, so still well inside it — not "too early", see chip-timing section).

**Wildcard #1 executed (GW3) — PERMANENT, not Free Hit.** Full rebuild mirroring Georgios Charitos (no-chip elite manager, top 2% globally last season, 5/15 squad overlap pre-wildcard — validated over a long low-noise window before committing). 10 transfers, correctly free (verified live: `wildcard` chip `status_for_entry: active`, `played_by_entry: [3]`, free-transfer `limit` untouched at 2 — see the fpl_actions.py fix below, an earlier print-statement bug falsely displayed "-32 pts" on this exact transaction).
**Wildcard vs Free Hit — don't confuse these, the consequences are opposite:** Wildcard changes are permanent (carry into GW4+ as the real squad going forward). Free Hit auto-reverts to the pre-chip squad after that single gameweek. Confirmed this was genuinely Wildcard three ways: (1) the code call used `wildcard=True`, `free_hit` was never set: (2) live account shows `wildcard: status_for_entry='active'`; (3) `freehit: status_for_entry='unavailable'` in the same check — if Free Hit had been played instead, the active/unavailable labels would be swapped. Always re-verify this specific way (check both chips' `status_for_entry` together, don't infer from just one) before assuming which one fired.

New squad (3-4-3): Verbruggen (GK) · Calafiori, White, Gabriel (DEF) · Groß, Janelt, **B.Fernandes (C)**, Mbeumo (MID) · João Pedro, Calvert-Lewin, **Haaland (VC)** (FWD). Bench: Forster (GK), Thomas, A.García (DEF), Slater (MID).

**GW5 update:** Captain flipped to Haaland (C) / Bruno (VC) after fresh matchup analysis showed City's GW3 fixture (vs Coventry) was the real edge, not lingering GW2 momentum on Bruno. **White → Gvardiol (GW5, free, 1 of 3 transfers used):** White showed a clean monotonic decline (11→7→2→1 across GW1-4) plus the squad was overexposed to Arsenal (3 of 5 DEF); Gvardiol fixes both — better recent form (33 pts vs 21) and independently validated at 44% no-chip elite ownership. DEF line now Calafiori, Gvardiol, Gabriel — 2 Arsenal instead of 3.
**Queued but not yet executed:** OUT Mbeumo + Janelt, IN Cole Palmer (62% elite ownership, #1 elite captain choice at 31%) + a cheap MID filler — funding confirmed (£12.9m + £0.2m bank vs Palmer's £9.7m, ~£3.4m left for the filler). Holding for a future week per explicit choice, 2 free transfers still banked. **Bruno held despite weak recent form (2,23,2,2 — one lucky week carrying the season) specifically because 88% of the no-chip elite cohort (n=141) still holds him** — a deliberate bet on elite-consensus signal over recent-trend signal; revisit if that ownership figure drops or his blanks continue.
**Data-quality note:** there are two players named "Palmer" in the pool — Cole Palmer (CHE, the one that matters) and Alex Palmer (IPS GK, injured/0 pts). A name-only lookup silently grabbed the wrong one once already — always disambiguate by `team` id when checking "Palmer."
Carried over unchanged: Gabriel, João Pedro, Calvert-Lewin, Haaland, Verbruggen (5 of 15). One deviation from an exact mirror: Janelt in for M.Sangaré (budget-forced, exact mirror was £0.3m over once minimum bench price floors — £4.0m GK/DEF, £4.5m MID — are accounted for).
Captaincy flipped to Bruno/Haaland-VC, matching what's now a five-way-converging signal (100% no-chip elite ownership at n=200, GW2's #1 scorer by far, Ibrahim Hassan's own captain, top of both close-squad comparisons, #1 `ep_next` projection) — not a one-week fluke.

## Staying competitive: gap-closing discipline (avoid the GW25 pattern)
Last season's turnaround didn't start until **GW25** — nearly two-thirds of the season spent behind before the climb began. A top-3 push can't repeat that: "monitor and reassess later" on a known gap is exactly how a slow start becomes a lost season. These are the operating rules for staying competitive on a weekly basis, not just reacting after a bad one.

1. **Two-strikes rule for identified gaps.** If a specific player shows up twice as a real signal — once in league spy's must-have/differential list, once again in a direct rival-squad comparison (rule 5) — close it via transfer within that week. Don't let a repeated, evidenced gap sit as "worth watching." *Case: Szoboszlai was a 70%-league-owned must-have in the GW1 league spy, then turned up again as a genuine point-scorer in the GW1 rival-squad diff — that's two strikes; it should already be closed rather than still pending.*
2. **Weight league ownership above global ownership in an 11-manager league.** With only 10 rivals, one manager's pick isn't averaged out the way it would be in a 500k-manager global pool — a rival owning an explosive player is a direct, visible swing against us. Treat league spy's MUST-HAVES (>70% rival ownership) as close to mandatory inclusion, even when the same player isn't a top global pick.
3. **Differentials augment consensus coverage, they don't replace it.** The squad leans differential by design (Guéhi, Rice, Anderson, Truffert, Ampadu) and that's validated by actual GW1 returns — keep it. But differentials work *alongside* owning the league's real consensus picks, not instead of them. Missing the league's actual consensus explosive picks is what produces a real gap, not the differential strategy itself.
4. **Validation-log trigger, not passive tracking.** If the same alternative method (pure value, composite score, etc.) beats our actual squad in 3 of the last 4 logged GWs, that's a formal trigger to reconsider the draft objective function — not something to keep noting without acting. One week is noise; a repeated pattern across several weeks is signal.
5. **Weekly rival-squad diff, not just aggregate league-spy stats.** League spy gives aggregated ownership/differential stats but doesn't show *why* a specific rival is ahead. Pull the top 2-3 rivals' actual GW picks (`https://fantasy.premierleague.com/api/entry/<rival_id>/event/<gw>/picks/`, rival entry IDs from `https://fantasy.premierleague.com/api/leagues-classic/1297714/standings/`) each week and diff directly against our squad. This is what actually surfaced the Szoboszlai/Ødegaard/Palmer gap in GW1 and separated "real squad edge" from "chip-timing edge" for the #1 spot — aggregate stats alone would have missed both.
6. **React to evidence, not to rank.** Being 7/11 after one week with only a 6-point *real* (non-chip) gap to first isn't a crisis by itself. The trigger to act is a specific, repeated, evidenced gap (rule 1) or genuine news (injury/transfer/manager change) — not the table looking bad in isolation. This cuts both ways: permission to hold when nothing concrete has changed, obligation to move when something has.

## Non-negotiables
1. **NEVER run `--auto` mode.** Known bugs: DGW multiplier too aggressive, ignores strategic plan, doesn't account for downstream blanks. Every transfer, captain call, chip activation, and lineup goes through conversation with the user first.
2. **Verify the team ID before trusting `config.py`.** FPL entry IDs can get recycled to a *different manager* between seasons — this happened at the start of this season (old ID 7907269 now belongs to an unrelated manager in Thailand; correct current ID is 7804745). Before pulling any squad data, hit `https://fantasy.premierleague.com/api/entry/<id>/` and confirm `player_first_name`/`player_last_name` actually say Najm Khamis. Don't assume a saved ID is still valid at the start of a new season.
3. **Auto-login (`FPLActions.login()` / `_selenium_login()`) is fixed and preferred — use it, not the manual browser flow.** It used to click "Join myPL" (a signup-tab CTA that's also `type="submit"`) instead of the real sign-in button, because the login page has a "Sign In"/"Join myPL" segmented-control tab switcher sitting above the actual form submit. Fixed by requiring the visible text to be exactly "Sign In" and skipping `segmented-controls__segment`-class buttons. Verified end-to-end with zero manual steps. The user explicitly wants auto-login used going forward, not manual browser login — only fall back to manual (bare browser, no auto-fill, read the result off the URL) if auto-login fails *and* you've confirmed via debug output it's not the same known class of bug. Sessions expire in hours, not days — expect to re-login most sessions, that's normal, not a sign something's broken.
4. **Pre-season bootstrap data is last season's numbers, not this season's.** `total_points`/`minutes`/`starts`/`points_per_game` stay as 2025-26 final tallies right up until GW1 kicks off, while `form`/`event_points` are correctly zeroed. Don't read a nonzero `total_points` in August as current-season output.

## Weekly review workflow (run before every deadline)
1. **Pull real squad + actual GW results.** `main.py --my-team --no-cache` gives the model's read, but always cross-check actual per-player points/minutes/bonus against `https://fantasy.premierleague.com/api/event/<gw>/live/` directly — the app's ❌/⚠️ availability icons can be stale relative to what actually happened (GW1 flagged Gabriel and H.Wilson as unavailable when both played 65-90 minutes fine and contributed).
2. **Run league spy** against the *current, correct* league: `main.py --league-spy --league-id 1297714 --no-cache` ("Gabriel missed the penalty"). The old "Chelsea are world champs" league isn't attached to the new entry ID this season — it needs to be rejoined via invite code if we want it back; don't assume it's still the active rival group.
3. **Club/manager context check.** Before trusting any player's expected output, check for club-level disruption — new manager, takeover talk, a squad mid-rebuild, injury crisis affecting the whole backline, etc. This isn't flavor text: Pep Guardiola leaving Man City for Enzo Maresca this summer is a live, current example, and Haaland's GW1 blank (2 pts) despite being the textbook-correct ownership-backed captain pick is a real data point for exactly this kind of risk. Do this check for every club we own a starter from, not just the obvious headline ones.
4. **Intra-squad matchup check.** Before locking the lineup/captain, scan the upcoming fixture list for cases where two of our own players are on opposite sides of the same match (our defender's clean sheet directly undercuts our attacker's goal threat, or vice versa). Flag it — it doesn't automatically mean benching either one, but it changes the realistic ceiling for that captain slot and should factor into the decision.
5. **Big-transfer adaptation-risk check.** A player who broke out at a smaller/mid-table club and then moved for a big fee to a bigger club carries real, evidenced first-season underperformance risk — independent of his underlying stats being genuinely elite. This is a recognized pattern, not superstition: Alexander Isak (23 goals at Newcastle → £150m to Liverpool, Sept 2025) managed 0 goals in his first 5 league games and only 2G+1A across 508 minutes by mid-season, driven by a missed preseason (transfer saga dragged on) plus a groin injury — multiple compounding factors, not just "adjustment." The same shape recurs historically: Timo Werner (RB Leipzig → Chelsea), Nicolas Pépé (Lille → Arsenal), Jadon Sancho (Dortmund → Man Utd), Antony (Ajax → Man Utd) all had materially worse first seasons than their sale-year form implied. Football-analytics circles flag this explicitly: a breakout season can be overpriced if it doesn't reflect a consistent trend, i.e. plain regression to the mean, on top of the transfer itself. **Apply this to any squad member who fits the pattern** — Anderson (Nottingham Forest breakout → £116m Man City move this summer) is the live case: expert analysis specifically notes his elite output was tied to a deeper role at Forest that City's system may not replicate, stacking role uncertainty on top of a new-manager system still forming (rule 3 above). Don't let strong underlying numbers alone override this — track actual minutes/role/output for the first 6-8 weeks before trusting normal underlying-data confidence on a player who fits this profile.
6. **Sanity-check against outside models before finalizing.** Don't build captain/transfer calls in a vacuum — cross-reference against at least one established public FPL projection source as a second opinion, especially when our pick diverges sharply from the field. We're not copying them, just using them as a gut-check. **Preferred source: FPL Review** (fplreview.com) — per `fplbench.com`'s independent accuracy benchmark (two methods: Free-Hit-style squad leaderboard, and mean absolute error of predicted vs actual points), FPL Review ranked #1 on both measures as of GW8 this season (546 leaderboard pts, 2.0710 MAE — even its free tier beat every paid competitor, including its own premium tier). Fantasy Football Scout and FantaLens were close behind; Fantasy Football Hub ranked notably lower (12th, 2.1222 MAE). Caveat: fplbench.com doesn't publish a granular week-by-week breakdown, only cumulative-to-date figures — treat this as solid but not fully granular evidence. **FPL's own `ep_next` is NOT a reliable substitute** — it repeatedly goes stale (exactly echoes trailing `form` instead of a real fixture-adjusted number) and has misled us multiple times this season; `chip_potency_scan.py` already auto-flags this, but don't lean on `ep_next` for ad hoc comparisons either.
7. **Only then** decide transfers, captain, chip usage, and lineup — through conversation, never auto-applied.
8. **Before the NEXT deadline, save a validation snapshot** (needed for the validation log below, since the FPL API overwrites `total_points`/`minutes`/etc. with current-season numbers once a GW goes live — the pre-deadline pool won't exist anymore otherwise):
   - `validation_snapshots/pre_gw{N}_players.json` — full player pool (same shape as the draft script's `players.json`)
   - `validation_snapshots/pre_gw{N}_fixture_difficulty.json`
   - `validation_snapshots/actual_gw{N}_squad.json` — our actual 15-man squad for that GW
   Do this *before* the deadline passes, not after.

## Weekly validation log (accumulate every GW, don't skip)
After each GW's results are in, run `python3 gw_validation.py --gw N` (needs the snapshot files from step 8 above, saved before that GW's deadline). It rebuilds alternative squads — pure ownership, pure points-per-price value, our own blended composite score, and a naive "just pick famous players" baseline — using only pre-deadline data, applies the same blind lineup/captain logic to each, and scores them on actual results. This is a real second opinion on our process, not just outcome-tracking.

**Read this over several weeks, not one.** A single GW is noise — the point is watching whether the same method keeps winning.

| GW | Ours | Pure Ownership | Pure Value | Composite | Naive Stars | Notes |
|---|---|---|---|---|---|---|
| 1 | 50 | 46 | **54** | 51 | 37 | Pure ownership underperformed — plausible explanation: pre-season ownership is hype/reputation, not the real in-season signal the season-long backtest is built on. Captain sensitivity: João Pedro would've been +9 over Haaland this week specifically. One data point — do not change the captaincy or draft rule off this alone. **Rival-squad follow-up:** #1 in the league (74) got +18 of that purely from an early Bench Boost — real non-chip XI was only 56, a 6-pt gap to us. #2 (71) and #3 (67) both captained Haaland like us; their real edge was owning Szoboszlai/Ødegaard/Palmer, not captaincy or draft method. See gap-closing rules above. |

## Statistical rigor for per-player form analysis — trend slopes are noise until proven otherwise
When comparing transfer targets on their game-by-game scores (GW1, GW2, GW3...), use these rules every time, not just when something looks off:

- **Never trust a linear trend ("+X pts/GW", "trending up/down") computed on 5 or fewer gameweeks.** Checked this explicitly on real squad data at n=5: fitting a least-squares slope and computing its standard error, every trend we'd calculated — including ones presented with real confidence (Groß +2.80/GW, Tarkowski +1.20/GW) — had a t-stat below the significance threshold (need |t|>3.18 at df=3 for p<0.05; the strongest case we found, Palmer at -2.27, still fell short). **All of it was statistical noise, not signal.** A single outlier week (e.g. one 23-point haul) distorts a 5-point regression far more than it would with 15-20 points, because each point carries outsized leverage at tiny n.
- **Realistic threshold for trusting a trend: ~8-10+ gameweeks minimum.** Before that, don't compute or cite a slope at all — it actively misleads by looking precise while carrying no real information.
- **What's valid at small n instead:** mean, median, standard deviation, coefficient of variation (CV = stddev/mean — normalizes volatility against scoring level, so a high-scorer and low-scorer with the same raw stddev aren't treated as equally risky), and blank-rate (% of weeks ≤2 pts). These describe the distribution of outcomes without any assumption about direction/ordering, so they're legitimate even at n=5 — though still a small sample, treat them as indicative, not conclusive.
- **A player's case should stand on these distributional stats alone.** If a recommendation leans on "and he's trending up" as a load-bearing part of the argument at low n, that's a flag to drop the trend claim and re-check whether the mean/CV/blank-rate alone still support the conclusion. Bruno's sell case is a good template: CV 1.35 (highest in any comparison run), 80% blank rate, median far below mean — stood entirely on distributional stats, never needed a trend claim.



## Protect-vs-gain balance (built into main.py since GW15)
Being in the top 4 means two jobs at once: hold off the managers just below, and gain on the ones just above. The tool now does both explicitly instead of always chasing differentials:
- **Targets** = rivals above us within `LEAGUE_NEARBY_WINDOW` (40) pts; **threats** = rivals below within 40. People outside that window aren't who we're racing this week.
- **Balance dial** (`LEAGUE_BALANCE = "auto"`): set each week from the gap to the next manager up vs the next one down (closer above → lean chase, closer below → lean protect), clamped to 25-75% so neither side is ever abandoned. GW15: 7 behind 3rd, 8 ahead of 5th → 52% chase. Override with a number in `config.py` if needed.
- **Transfers** are tagged **GAIN** (none of the targets own him: every point closes the gap) or **COVER** (≥50% of targets+threats own him: a haul can't cost us ground). One capped nudge (~0.85-1.35x) replaces the old stack of five differential multipliers (up to ~2.3x). The output prints the GAIN/COVER split of the free moves plus an **Exposure** list (players nearby rivals own that we won't).
- **Captain** keeps the shield-first rule from the captaincy section below: a **SHIELD** (≥50% of nearby rivals own) is the default; a **SWORD** (0 targets own) only takes the armband if its expected points beat the shield's by `CAPTAIN_SWORD_MARGIN x (1 - balance)` (~14% at 52%).

**GW15 bug fixes, so older output isn't trusted blindly:** (1) fixture lists started at the last *finished* GW (FPL keeps it marked "current" until the next deadline), so captain picks used already-played games and showed two opponents that looked like a DGW. Forward-looking code now uses `get_planning_gameweek()`. (2) Free transfers were always assumed to be 1 and bank £0, so extra moves were mislabelled as -4 hits; now rebuilt from public history (`compute_free_transfers`; Wildcard/Free Hit weeks freeze the count with no +1, matching the GW3 note above that the limit stayed at 2). (3) Rivals who played Free Hit had their one-week squad counted as their real team; now uses their previous week. (4) Chip advice measured time to GW38 instead of the chip's own expiry (first-half chips expire after GW19), so it said "save for DGW" with no DGW before expiry.

## Captaincy rule (backtest-proven — don't abandon it after one bad week)
`ownership × form` dominates captain selection. Pure ownership had the strongest single-factor correlation (0.283) across a full-season backtest. The rule: highest global + league ownership premium with a decent fixture wins the armband, full stop — don't overthink it, don't chase a differential for the armband. Differentials belong in transfer decisions, never the captaincy, unless/until several weeks of data suggest the *rule itself* is broken (not just one bad outcome).

**GW1 stress test:** Haaland captained (correct process — 80% league ownership, 69% global, clear #1 by every backtest metric) blanked for 2 pts while VC João Pedro returned 11. This is **variance, not a process failure** — 4/10 rivals also captained Haaland that week. One bad week isn't evidence to change a season-long rule. Track it if it repeats; don't react to it once.

## Free Hit model — already built, verified, DO NOT rebuild from scratch
This exists and has been used (per chip history, played GW25 last season). Correcting an earlier
mistake in this doc: it is NOT missing.

- **Squad builder:** `RecommendationEngine.get_free_hit_squad()` in `output/recommendations.py`
  (~line 863) — builds a fresh 15-man squad from scratch (greedy, not ILP: sorts all available
  players by `overall_score` descending, fills positions respecting 2/5/5/3, the 3-per-club cap,
  and a budget-reservation check so it doesn't paint itself into a corner on the last few slots).
  Returns the new squad plus the transfer list vs. the current squad.
- **Entry point:** `main.py`'s `prompt_free_hit_squad()` (Phase 1-FH), wired into the `--auto`
  chip-activation flow when Free Hit is the selected chip.
- **Timing decision (separate from squad building):** `analysis/chip_optimizer.py`
  `_recommend_free_hit()` / `_value_free_hit_gw()` decides *when* to recommend playing it, scored
  high for blank gameweeks and moderately for big double gameweeks, using `config.EXPECTED_BGW`/
  `EXPECTED_DGW` and live fixture-count data.
- **Real gap worth knowing about:** the squad-*building* step uses `score_player()`/`overall_score`
  — the same season-long selection score used for regular transfers. With `PURE_OWNERSHIP_MODE`
  currently true (100% ownership weight per position in `config.POSITION_WEIGHTS`), that score
  has no explicit blank-gameweek hard-exclusion or double-gameweek upweighting built into player
  *selection* itself — the BGW/DGW awareness lives entirely in the chip-optimizer's timing
  decision, not in which players get picked for the Free Hit XI. Worth a look before the first
  real blank gameweek this season: confirm `get_free_hit_squad()` is actually filtering out
  players with zero fixtures in the target GW (it may be doing this implicitly via fixture data
  elsewhere in the pipeline — verify, don't assume, before relying on it for a real BGW).

## Mirror-the-elite squad strategy (multi-week convergence, not a one-off)
Treat "what do genuinely skilled managers own" as a standing input to transfer decisions,
not a curiosity we checked once. Discipline is in *which* signal to trust and how fast to
move on it — this is not "copy whoever's #1 right now" (see the chip-timing warning below).

1. **Weekly signal-gathering** (cheap now the tooling exists): `no_chip_scan.py --refresh-only`
   (~1s) for the skill-driven cohort, plus league spy for our own league's must-haves,
   compared against our current squad, every week before the deadline.
2. **Conviction tiers — not every signal is acted on the same way:**
   - **Tier 1 (act immediately, no debate):** high ownership across our own league spy
     *and* the no-chip elite cohort *and* our own draft signal, independently. Calafiori
     is the model case (four-for-four across every cohort checked). Close within the week,
     fund however necessary.
   - **Tier 2 (real signal, weigh against budget):** high ownership in *one* elite cohort
     only (e.g. Szoboszlai: 40-50% elite, weaker corroboration elsewhere). Prioritize over
     Tier 3, but don't sell a proven core piece just to force it in.
   - **Tier 3 (differential, opportunistic only):** good output, low elite ownership (e.g.
     Groß: 15 pts/2wk output but only 10% of the no-chip elite cohort owns him, doesn't
     crack the top-15 chip-boosted list at all). Use only when budget is already idle after
     closing Tier 1/2 gaps — never the primary reason for a transfer.
3. **Protect the validated core; fund transfers from pieces with actual negative evidence.**
   Players independently confirmed by our own results (Guéhi, Rice, João Pedro,
   Calvert-Lewin, Haaland) don't get sold to chase elite ownership — they're already what
   elite managers are converging on. Fund transfers from zero-minutes / no-role / adaptation-
   risk-materialized pieces instead (Senesi/Zubimendi GW3 cuts are the template).
4. **Track convergence as a number.** Weekly metric: squad overlap % with the no-chip elite
   consensus (players >50% owned in that cohort). Watching this rise or stall over 4-5 weeks
   is a better health check than the raw league table early in the season, when rank is noisy.
5. **Wildcard trigger, so we're not just patching forever.** If 3+ Tier-1 signals are missing
   simultaneously and can't be closed within 2 GWs of free transfers without gutting the
   validated core, that's the line to consider Wildcarding instead of a slow incremental
   chase with hits along the way. Not there yet as of GW3 (just Calafiori) — but the
   threshold is set in advance, not decided in the moment.

## No-chip elite manager scan — use `no_chip_scan.py`, don't rebuild ad hoc
Early-season global "Overall" rank leaderboards (first 3-4 GWs) are dominated by chip
timing, not skill — as of GW2, **0 of the top 200** and only **~11 of the top 2000**
global managers had used zero chips. Mirroring "whoever's #1 right now" risks copying a
lucky chip gamble, not a repeatable process. The genuinely skill-driven signal is the
small no-chip cohort further down the leaderboard (first appears around global rank
~350-400) — checking their ownership/captain patterns is a legitimate cross-check
(it independently confirmed Calafiori at 100% ownership among this cohort, on top of
our own draft signal, our league's 70%, and the chip-boosted top-15's 87%).

**Use `no_chip_scan.py`, do not write a fresh sequential scan script each time** — the
first ad hoc version took several minutes (sequential requests + full rescan from
scratch every run). The checked-in version is ~50x faster on repeat runs because:
- A confirmed chip-user is excluded **forever** (chips don't get "unused") — cached in
  `no_chip_scan_cache.json`, never re-checked again.
- The "still clean" cohort only needs one re-verification per gameweek, not a full
  rescan from page 1.
- Requests run concurrently (`aiohttp` + semaphore) instead of sequential `sleep()` calls.

```bash
python3 no_chip_scan.py --scan-new 2000 --gw <N> --top 15   # first scan of the season / expand pool
python3 no_chip_scan.py --refresh-only --gw <N> --top 15    # cheap weekly re-check (~1s)
```

## Chip potency scan — use `chip_potency_scan.py` every week, don't re-derive manually
Checks whether THIS gameweek's actual conditions justify Bench Boost, Triple Captain, or Free
Hit, using our live squad + fixture difficulty + `ep_next` — instead of re-deriving "is this a
good chip week" from scratch in conversation each time (which is what happened for several GW6
turns before this tool existed).

```bash
python3 chip_potency_scan.py --gw <N> --login        # first run / after any transfer (refreshes squad_cache.json)
python3 chip_potency_scan.py --gw <N>                # reuse cached squad (no login needed)
```

What it checks and why:
- **Free Hit**: flags if any currently-owned player's team has no fixture that GW (blank-GW signal).
- **Bench Boost**: flags dead bench slots (0 minutes all season — these need fixing via transfer
  before BB is viable regardless of fixtures) and sums bench `ep_next` as a rough strength read.
- **Triple Captain**: compares the best captain option's `ep_next` against the next-best, looking
  for both a high absolute projection AND a wide gap (tripling a marginal captain isn't worth the
  chip).

**Known data trap it auto-flags: `ep_next` sometimes exactly equals trailing `form`.** This means
FPL hasn't recalculated the fixture-adjusted projection yet - it's an echo of recent form, not a
real fixture read. Hit this directly on a GW6 check: Groß showed `ep_next=15.5` with an 8-point
gap over the next option, which looked like a slam-dunk Triple Captain case, until `form` turned
out to be the exact same 15.5 - purely stale, not a real signal. The tool now detects this
(`ep_next == form`) and prints a caution instead of a recommendation. Always heed that flag; don't
average or split the difference on a stale number.
Commit `no_chip_scan_cache.json` after each run so the cache persists across sessions.

## Squad-draft learnings (carried over from the offseason build)
- ILP (`pulp`) beats greedy heuristics for squad selection — maximize a score subject to budget/position/club constraints; it finds combinations a human wouldn't (e.g. it found we could keep Guéhi *and* add Gabriel by trimming elsewhere, instead of a straight 1-for-1 swap that was the original ask).
- Point totals pulled from the FPL API are ground truth (official data) — no need to "verify" those against outside sources. Transfer/manager/injury *context* absolutely does need a live web search, though — training-data knowledge goes stale fast, and a full summer transfer window's worth of moves (plus a manager change at a top-6 club) was completely invisible without searching for it.
- FPL's defensive contribution scoring category (tackles + interceptions + clearances/recoveries per match) is still underpriced by casual ownership — it's a legitimate, repeatable differential edge (Guéhi, Anderson, Senesi, Ampadu, Rice, Truffert all built their season-opener value this way), not just noise. Keep hunting for this category specifically when identifying differentials.
- Missing a league "must-have" is a distinct, more targeted risk than missing a *global* template pick. GW1 league spy showed Calafiori and Szoboszlai at 70% ownership *within our specific 11-man league* that we don't own. **Status: two-strikes, should be closed** (see gap-closing rule 1 above) — Szoboszlai showed up again independently in the GW1 rival-squad diff as a real point-scorer for two of the three managers ahead of us.

## Open questions to revisit (not settled — track, don't act on yet)
- Should the captaincy rule ever defer to a same-week ownership-vs-form gap this large (Haaland form 2.0 vs João Pedro form 11.0, both proven premiums, same GW)? Current answer is no — season-long backtest still wins — but if this keeps recurring it deserves real analysis, not a one-off reaction.
- "Gabriel missed the penalty" has 11 managers this season vs. 10 in last season's "Chelsea are world champs" — confirm whether it's genuinely the same rival group under a new league ID/name, or an actually different league, since standings/history don't carry over automatically.

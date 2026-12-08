"""
Chip potency scan: a weekly check for whether THIS gameweek is a good week
to play Bench Boost, Triple Captain, or Free Hit - using our actual current
squad, live fixture difficulty, and FPL's own ep_next projection.

Does NOT recommend playing a chip just because it's "available" - it scores
the specific conditions each chip needs and tells you how far this week is
from that bar, so the decision is evidence-based rather than a gut call
re-derived from scratch each time.

Chip conditions checked:
  - Bench Boost: needs a genuinely strong bench (all 4 playing, no zero-
    minute players, decent combined projection) AND ideally the whole 15
    having good fixtures simultaneously, not just the XI.
  - Triple Captain: needs a captain option with both a big ep_next AND a
    wide gap over the next-best option (tripling a marginal captain isn't
    worth burning the chip) - a lopsided fixture (large home/away
    difficulty gap) is the strongest supporting signal.
  - Free Hit: needs a blank-gameweek signal - one or more of our currently
    owned players' teams having NO fixture in the target gameweek.

Usage:
  python3 chip_potency_scan.py --gw 6                  # uses cached squad
  python3 chip_potency_scan.py --gw 6 --login           # fetch live squad first
  python3 chip_potency_scan.py --gw 6 --squad-ids 109,8,391,4,...
"""
import argparse
import asyncio
import json
import urllib.request
from pathlib import Path

SQUAD_CACHE = Path(__file__).parent / "squad_cache.json"


def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.load(resp)


async def fetch_live_squad():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data.fpl_actions import FPLActions

    fa = FPLActions(7804745)
    ok = await fa.login()
    if not ok:
        raise SystemExit("Login failed - cannot fetch live squad.")
    info = await fa.get_squad_with_budget()
    await fa.close()
    return info["squad_ids"]


def load_cached_squad():
    if SQUAD_CACHE.exists():
        return json.loads(SQUAD_CACHE.read_text())["squad_ids"]
    raise SystemExit(
        "No cached squad found. Run with --login once to populate "
        f"{SQUAD_CACHE.name}, or pass --squad-ids explicitly."
    )


def save_squad_cache(squad_ids):
    SQUAD_CACHE.write_text(json.dumps({"squad_ids": squad_ids}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gw", type=int, required=True)
    ap.add_argument("--login", action="store_true", help="Fetch live squad via FPL login")
    ap.add_argument("--squad-ids", type=str, help="Comma-separated player IDs (override)")
    args = ap.parse_args()

    if args.squad_ids:
        squad_ids = [int(x) for x in args.squad_ids.split(",")]
    elif args.login:
        squad_ids = asyncio.run(fetch_live_squad())
        save_squad_cache(squad_ids)
    else:
        squad_ids = load_cached_squad()

    bs = fetch_json("https://fantasy.premierleague.com/api/bootstrap-static/")
    fixtures = fetch_json(f"https://fantasy.premierleague.com/api/fixtures/?event={args.gw}")
    pmap = {e["id"]: e for e in bs["elements"]}
    pos_map = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

    # team_id -> this GW's fixture difficulty (None if no fixture = blank)
    team_difficulty = {}
    teams_with_fixture = set()
    for f in fixtures:
        team_difficulty[f["team_h"]] = f["team_h_difficulty"]
        team_difficulty[f["team_a"]] = f["team_a_difficulty"]
        teams_with_fixture.add(f["team_h"])
        teams_with_fixture.add(f["team_a"])

    squad = [pmap[pid] for pid in squad_ids if pid in pmap]

    print(f"=== CHIP POTENCY SCAN - GW{args.gw} ===\n")

    # --- Free Hit: blank-gameweek check ---
    blanking = [p for p in squad if p["team"] not in teams_with_fixture]
    print("--- FREE HIT ---")
    if blanking:
        names = ", ".join(p["web_name"] for p in blanking)
        print(f"BLANK GW SIGNAL: {len(blanking)} owned player(s) have no fixture: {names}")
        print("-> Free Hit is worth seriously considering this week.\n")
    else:
        print(f"No blanks detected - all {len(squad)} squad members have a GW{args.gw} fixture.")
        print("-> Free Hit not indicated this week.\n")

    # --- Bench Boost: bench strength check ---
    # Assume last 4 squad_ids passed/cached are the bench (position 12-15),
    # matching our own convention (GK, then outfield bench order).
    bench = squad[-4:] if len(squad) == 15 else []
    print("--- BENCH BOOST ---")
    if not bench:
        print("Could not identify bench (need exactly 15 squad IDs in position order).\n")
    else:
        dead = [p for p in bench if p["minutes"] == 0]
        bench_total_ep = sum(float(p["ep_next"] or 0) for p in bench)
        for p in bench:
            fd = team_difficulty.get(p["team"], "?")
            flag = " [DEAD - 0 mins all season]" if p["minutes"] == 0 else ""
            print(f"  {p['web_name']:16} {pos_map[p['element_type']]:4} ep_next={p['ep_next']:>5} fixture_diff={fd}{flag}")
        print(f"  Bench combined ep_next: {bench_total_ep:.1f}")
        if dead:
            print(f"-> NOT RECOMMENDED: {len(dead)} bench slot(s) are dead (0 minutes all season). Fix bench before considering BB.\n")
        elif bench_total_ep >= 15:
            print("-> Bench looks strong enough to consider Bench Boost this week.\n")
        else:
            print("-> Bench is playable but unremarkable - BB would add modest value, not a standout week.\n")

    # --- Triple Captain: best vs next-best gap ---
    print("--- TRIPLE CAPTAIN ---")
    starters = [p for p in squad if p["status"] == "a"]
    ranked = sorted(starters, key=lambda p: -float(p["ep_next"] or 0))
    if len(ranked) >= 2:
        best, second = ranked[0], ranked[1]
        gap = float(best["ep_next"] or 0) - float(second["ep_next"] or 0)
        best_fd = team_difficulty.get(best["team"], "?")
        stale_best = float(best["ep_next"] or -1) == float(best["form"] or -2)
        stale_second = float(second["ep_next"] or -1) == float(second["form"] or -2)
        print(f"  Best option:   {best['web_name']:16} ep_next={best['ep_next']} fixture_diff={best_fd}" + (" [STALE - ep_next==form, not fixture-adjusted yet]" if stale_best else ""))
        print(f"  Next best:     {second['web_name']:16} ep_next={second['ep_next']}" + (" [STALE]" if stale_second else ""))
        print(f"  Gap: {gap:.1f} pts")
        if stale_best or stale_second:
            print("-> CAUTION: ep_next exactly equals trailing form for one or both options - FPL likely hasn't recalculated against this GW's fixture yet. Don't trust this gap at face value; re-check closer to deadline or cross-reference fixture difficulty manually.\n")
        elif gap >= 3.0 and float(best["ep_next"] or 0) >= 7.0:
            print(f"-> Strong Triple Captain week for {best['web_name']} - big projection AND a wide gap over the next option.\n")
        elif gap >= 3.0:
            print(f"-> Wide gap, but {best['web_name']}'s own projection isn't elite this week - marginal case.\n")
        else:
            print("-> Captain options are close together - tripling isn't clearly better than a normal double this week.\n")


if __name__ == "__main__":
    main()

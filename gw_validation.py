"""
GW validation backtest: compare our actual squad against alternative draft/
transfer methods, using ONLY data available before that gameweek's deadline,
scored against actual results. Also checks captain sensitivity on our real
squad. Designed to run once per GW and feed a running log in
.claude/skills/fpl-strategy/SKILL.md.

Requires two files saved BEFORE the deadline (part of the weekly workflow):
  validation_snapshots/pre_gw{N}_players.json   - full player pool snapshot
  validation_snapshots/pre_gw{N}_fixture_difficulty.json
  validation_snapshots/actual_gw{N}_squad.json  - our actual 15-man squad

Usage: python3 gw_validation.py --gw 1
"""
import argparse
import json
import math
import urllib.request
from collections import defaultdict
from pathlib import Path

import pulp

SNAP_DIR = Path(__file__).parent / "validation_snapshots"
POS_COUNT = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
BAD_STATUS = {"i", "s", "u", "n"}


def fetch_live(gw):
    url = f"https://fantasy.premierleague.com/api/event/{gw}/live/"
    with urllib.request.urlopen(url) as resp:
        return json.load(resp)


def is_available(p):
    if p["status"] in BAD_STATUS:
        return False
    if p["chance_of_playing"] is not None and p["chance_of_playing"] < 75:
        return False
    return True


def make_composite_score(fixture_diff, avg_fd):
    def composite_score(p):
        ppg = p["points_per_game"] or 0.0
        xgi90 = p["xgi_per_90"] or 0.0
        own = p["selected_by_percent"] or 0.0
        starts, minutes = p["starts"], p["minutes"]
        fd = fixture_diff.get(p["team_id"], avg_fd)
        fb = avg_fd - fd
        proven = minutes >= 900
        if proven:
            rel = min(starts / 30.0, 1.0)
            base = ppg * (0.55 + 0.45 * rel)
            mult = 18.0 if p["position"] == "FWD" else 11.0
            return base + 0.35 * xgi90 * mult + math.sqrt(own) * 0.12 + 0.6 * fb
        return math.sqrt(own) * 0.35 + 0.3 * fb

    return composite_score


def build_squad_ilp(rows, objective_key, cap_unproven=3, label=""):
    prob = pulp.LpProblem(f"squad_{label}", pulp.LpMaximize)
    x = {p["id"]: pulp.LpVariable(f"x_{p['id']}", cat="Binary") for p in rows}
    prob += pulp.lpSum(x[p["id"]] * p[objective_key] for p in rows)
    prob += pulp.lpSum(x[p["id"]] for p in rows) == 15
    prob += pulp.lpSum(x[p["id"]] * p["price"] for p in rows) <= 100.0
    for pos, cnt in POS_COUNT.items():
        prob += pulp.lpSum(x[p["id"]] for p in rows if p["position"] == pos) == cnt
    by_team = defaultdict(list)
    for p in rows:
        by_team[p["team_id"]].append(p)
    for plist in by_team.values():
        prob += pulp.lpSum(x[p["id"]] for p in plist) <= 3
    if cap_unproven is not None:
        prob += pulp.lpSum(x[p["id"]] for p in rows if p["minutes"] < 900) <= cap_unproven
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    return [p for p in rows if x[p["id"]].value() == 1]


def naive_stars_squad(rows):
    selected, team_counts, budget = [], defaultdict(int), 100.0
    for pos, cnt in POS_COUNT.items():
        pool = sorted([p for p in rows if p["position"] == pos], key=lambda p: -p["total_points"])
        picked = 0
        for p in pool:
            if picked >= cnt:
                break
            if team_counts[p["team_id"]] >= 3 or p["price"] > budget:
                continue
            selected.append(p)
            team_counts[p["team_id"]] += 1
            budget -= p["price"]
            picked += 1
    return selected


def best_lineup_and_score(squad, actual_pts):
    gk = max([p for p in squad if p["position"] == "GKP"], key=lambda p: p["_score"])
    defs = sorted([p for p in squad if p["position"] == "DEF"], key=lambda p: -p["_score"])
    mids = sorted([p for p in squad if p["position"] == "MID"], key=lambda p: -p["_score"])
    fwds = sorted([p for p in squad if p["position"] == "FWD"], key=lambda p: -p["_score"])

    best_combo, best_score = None, -1
    for d in range(3, 6):
        for m in range(2, 6):
            for f in range(1, 4):
                if d + m + f != 10:
                    continue
                if d > len(defs) or m > len(mids) or f > len(fwds):
                    continue
                combo = defs[:d] + mids[:m] + fwds[:f]
                s = sum(p["_score"] for p in combo)
                if s > best_score:
                    best_score, best_combo = s, combo

    starting = [gk] + best_combo
    captain = max(starting, key=lambda p: p["_score"])
    total = sum(
        actual_pts.get(p["id"], 0) * (2 if p["id"] == captain["id"] else 1) for p in starting
    )
    return total, captain, starting


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gw", type=int, required=True)
    args = ap.parse_args()
    gw = args.gw

    players_path = SNAP_DIR / f"pre_gw{gw}_players.json"
    fd_path = SNAP_DIR / f"pre_gw{gw}_fixture_difficulty.json"
    squad_path = SNAP_DIR / f"actual_gw{gw}_squad.json"
    for p in (players_path, fd_path, squad_path):
        if not p.exists():
            raise SystemExit(f"Missing snapshot: {p}. Save it before the GW{gw} deadline.")

    players = json.loads(players_path.read_text())
    fixture_diff = {int(k): v for k, v in json.loads(fd_path.read_text()).items()}
    our_squad = json.loads(squad_path.read_text())

    live = fetch_live(gw)
    actual_pts = {e["id"]: e["stats"]["total_points"] for e in live["elements"]}

    avg_fd = sum(fixture_diff.values()) / len(fixture_diff)
    composite_score = make_composite_score(fixture_diff, avg_fd)

    rows = [p for p in players if is_available(p)]
    for p in rows:
        p["_score"] = composite_score(p)
        p["_value"] = (p["total_points"] or 0) / p["price"] if p["price"] else 0

    rows_by_id = {p["id"]: p for p in rows}
    for p in our_squad:
        src = rows_by_id.get(p["id"])
        p["_score"] = src["_score"] if src else composite_score(p)
        p["_value"] = src["_value"] if src else ((p["total_points"] or 0) / p["price"])

    methods = {
        "OURS (actual)": our_squad,
        "PURE OWNERSHIP": build_squad_ilp(rows, "selected_by_percent", label="own"),
        "PURE VALUE": build_squad_ilp(rows, "_value", label="value"),
        "COMPOSITE SCORE": build_squad_ilp(rows, "_score", label="composite"),
        "NAIVE STARS": naive_stars_squad(rows),
    }

    print(f"=== GW{gw} VALIDATION ===\n")
    print(f"{'METHOD':20} {'SCORE':>6}  CAPTAIN")
    print("-" * 60)
    for name, squad in methods.items():
        score, captain, _ = best_lineup_and_score(squad, actual_pts)
        print(f"{name:20} {score:>6}  {captain['web_name']} ({actual_pts.get(captain['id'], 0)}pts x2)")


if __name__ == "__main__":
    main()

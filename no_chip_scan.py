"""
Find genuinely skill-driven top FPL managers: those in the global "Overall"
league who have NOT used any chip yet this season, ranked by total points.

Built to be re-run every gameweek cheaply, unlike a from-scratch scan:
  1. A chip-user is chip-used FOREVER - once confirmed, permanently excluded
     from future checks. Cached in no_chip_scan_cache.json.
  2. A "still clean" manager only needs re-checking once per gameweek (has
     they used a chip since last check?), not re-scanned from page 1 every
     time.
  3. Requests run concurrently (aiohttp + a semaphore), not sequentially
     with sleep() - this is the single biggest speed win versus the
     original ad-hoc script (minutes -> seconds for a re-run).

Usage:
  python3 no_chip_scan.py --scan-new 500   # check 500 new top-ranked candidates
  python3 no_chip_scan.py --refresh-only   # just re-verify cached "clean" managers
  python3 no_chip_scan.py --top 15         # show ownership among top N no-chip managers
"""
import argparse
import asyncio
import json
from pathlib import Path

import aiohttp

CACHE_FILE = Path(__file__).parent / "no_chip_scan_cache.json"
OVERALL_LEAGUE_ID = 314
CONCURRENCY = 15


def load_cache():
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text())
    return {"chip_users": [], "no_chip": {}, "last_scanned_page": 0, "last_checked_gw": 0}


def save_cache(cache):
    CACHE_FILE.write_text(json.dumps(cache, indent=2))


async def fetch_json(session, sem, url):
    async with sem:
        async with session.get(url, headers={"User-Agent": "Mozilla/5.0"}) as resp:
            if resp.status != 200:
                return None
            return await resp.json()


async def get_standings_page(session, sem, page):
    return await fetch_json(
        session, sem,
        f"https://fantasy.premierleague.com/api/leagues-classic/{OVERALL_LEAGUE_ID}/standings/?page_standings={page}",
    )


async def check_chip_used(session, sem, entry_id):
    d = await fetch_json(session, sem, f"https://fantasy.premierleague.com/api/entry/{entry_id}/history/")
    if d is None:
        return None
    return bool(d.get("chips"))


async def scan_new(cache, n_candidates):
    known_ids = set(cache["chip_users"]) | set(int(k) for k in cache["no_chip"])
    start_page = cache["last_scanned_page"] + 1

    async with aiohttp.ClientSession() as session:
        sem = asyncio.Semaphore(CONCURRENCY)
        page = start_page
        new_candidates = []
        while len(new_candidates) < n_candidates:
            d = await get_standings_page(session, sem, page)
            if not d or not d["standings"]["results"]:
                break
            for r in d["standings"]["results"]:
                if r["entry"] not in known_ids:
                    new_candidates.append(r)
            page += 1
            if page - start_page > 200:  # safety cap
                break

        print(f"Fetched {len(new_candidates)} new candidates (pages {start_page}-{page - 1})")

        results = await asyncio.gather(
            *[check_chip_used(session, sem, r["entry"]) for r in new_candidates]
        )

        for r, used in zip(new_candidates, results):
            if used is None:
                continue
            if used:
                cache["chip_users"].append(r["entry"])
            else:
                cache["no_chip"][str(r["entry"])] = {
                    "player_name": r["player_name"],
                    "entry_name": r["entry_name"],
                    "total": r["total"],
                    "rank": r["rank"],
                }

        cache["last_scanned_page"] = page - 1
        found = sum(1 for u in results if u is False)
        print(f"Found {found} new no-chip managers (cache now has {len(cache['no_chip'])} total)")


async def refresh_clean_list(cache, current_gw):
    """Re-verify cached 'no_chip' managers haven't used a chip since last check."""
    if cache.get("last_checked_gw") == current_gw:
        print("Already refreshed this gameweek, skipping re-check.")
        return

    ids = list(cache["no_chip"].keys())
    async with aiohttp.ClientSession() as session:
        sem = asyncio.Semaphore(CONCURRENCY)
        results = await asyncio.gather(*[check_chip_used(session, sem, int(i)) for i in ids])

        # Also refresh their total points while we're at it
        standings_cache = {}
        for eid, used in zip(ids, results):
            if used is None:
                continue
            if used:
                cache["chip_users"].append(int(eid))
                del cache["no_chip"][eid]

    cache["last_checked_gw"] = current_gw
    print(f"Re-verified {len(ids)} managers; {len(cache['no_chip'])} still clean.")


async def show_ownership(cache, top_n, current_gw):
    top = sorted(cache["no_chip"].values(), key=lambda r: -r["total"])[:top_n]
    id_by_entry = {v["entry_name"]: k for k, v in cache["no_chip"].items()}
    entries = [
        (eid, v) for eid, v in cache["no_chip"].items()
        if v in top or True
    ]
    ranked = sorted(cache["no_chip"].items(), key=lambda kv: -kv[1]["total"])[:top_n]

    print(f"\n=== Top {len(ranked)} no-chip managers ===")
    for eid, v in ranked:
        print(f"  {v['total']:4}pts  {v['player_name']} ({v['entry_name']})  entry={eid}")

    async with aiohttp.ClientSession() as session:
        sem = asyncio.Semaphore(CONCURRENCY)
        picks_list = await asyncio.gather(
            *[fetch_json(session, sem,
                         f"https://fantasy.premierleague.com/api/entry/{eid}/event/{current_gw}/picks/")
              for eid, _ in ranked]
        )

    bs = await fetch_bootstrap()
    pmap = {e["id"]: e["web_name"] for e in bs["elements"]}

    from collections import Counter
    own_counter, cap_counter = Counter(), Counter()
    n = 0
    for picks in picks_list:
        if not picks:
            continue
        n += 1
        for p in picks["picks"]:
            own_counter[pmap.get(p["element"], "?")] += 1
            if p["is_captain"]:
                cap_counter[pmap.get(p["element"], "?")] += 1

    print(f"\n=== Ownership among these {n} (GW{current_gw}) ===")
    for name, cnt in own_counter.most_common(20):
        print(f"{name:16} {cnt}/{n} ({cnt/n*100:.0f}%)")
    print("\n=== Captain choices ===")
    for name, cnt in cap_counter.most_common(10):
        print(f"{name:16} {cnt}/{n}")


async def fetch_bootstrap():
    async with aiohttp.ClientSession() as session:
        async with session.get("https://fantasy.premierleague.com/api/bootstrap-static/") as resp:
            return await resp.json()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-new", type=int, default=0, help="Check this many new candidates")
    ap.add_argument("--refresh-only", action="store_true", help="Re-verify cached clean list")
    ap.add_argument("--top", type=int, default=15, help="Show ownership among top N no-chip managers")
    ap.add_argument("--gw", type=int, required=True, help="Current gameweek (for picks lookup)")
    args = ap.parse_args()

    cache = load_cache()

    if args.scan_new:
        await scan_new(cache, args.scan_new)
        save_cache(cache)

    if args.refresh_only or args.scan_new:
        await refresh_clean_list(cache, args.gw)
        save_cache(cache)

    await show_ownership(cache, args.top, args.gw)


if __name__ == "__main__":
    asyncio.run(main())

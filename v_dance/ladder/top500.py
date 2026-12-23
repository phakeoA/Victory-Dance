"""The top-500 tracker — the goal's metric, live (USER 10-04: stay in the Reg M-C top 500 CONSISTENTLY).

    .venv/Scripts/python.exe -X utf8 -m v_dance.ladder.top500 [--since 2026-10-04T16:42] [--arm rewardv2_g18]
                                                              [--simulate] [--no-fetch] [--line 1605]

1. THE LINE — the official ladder's top list (``pokemonshowdown.com/ladder/<format>.json``, read-only): the Elo at
   rank 500 and where each of our accounts stands now. The line moves, so every fetch is appended to
   ``artifacts/ladder_line/<format>.jsonl`` (the last one is reused by ``--no-fetch``).
2. PER ARM x ACCOUNT — the bench log (``artifacts/human_benchmark/human_bench.jsonl``; online games that logged both
   ratings): games, W-L, the PERFORMANCE RATING (the maximum-likelihood Elo given each opponent's pre-battle rating
   and the result) ± 1 SE, the share of games PLAYED at or above the line (our pre-battle rating) and the peak.
   The performance rating is the level the ladder Elo wanders around; the peak is luck.
3. ``--simulate`` — what that level means for the goal: the ladder Elo as a random walk around it (Showdown's K: 40
   from 1350 to 1600, 32 above; the matchmaking = our logged opponent-minus-us rating gaps) → the share of games
   spent above the line, and the level needed to be above it 50 / 80 / 90 % of the time.
Standard library only; never writes outside ``artifacts/ladder_line``."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

_REPO = Path(__file__).resolve().parents[2]
BENCH = _REPO / "artifacts" / "human_benchmark" / "human_bench.jsonl"
LINE_DIR = _REPO / "artifacts" / "ladder_line"
LADDER_URL = "https://pokemonshowdown.com/ladder/{fmt}.json"
DEFAULT_FORMAT = "gen9championsvgc2026regmc"
ACCOUNTS = ("victoriousdancing", "encorefn")
RANK = 500

Game = Tuple[float, float, bool]          # (opponent's pre-battle rating, ours, we won)


# ── 1. the line ──────────────────────────────────────────────────────────────────────────────────────────────
def fetch_ladder(fmt: str, timeout: float = 15.0) -> dict:
    req = urllib.request.Request(LADDER_URL.format(fmt=fmt), headers={"User-Agent": "VictoryDance (top-500 tracker)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def line_from(ladder: dict, rank: int = RANK) -> Tuple[Optional[float], int]:
    """(the Elo at ``rank``, how many players are listed). Fewer listed than ``rank`` → the last listed Elo (the
    list's own floor; the caller says so); an empty list → None."""
    elos = sorted((float(e["elo"]) for e in ladder.get("toplist") or []), reverse=True)
    if not elos:
        return None, 0
    return elos[min(rank, len(elos)) - 1], len(elos)


def standings(ladder: dict, userids: Iterable[str] = ACCOUNTS) -> Dict[str, Optional[Tuple[int, float]]]:
    """{userid: (rank, elo)} for our accounts in the top list now (None = not listed)."""
    top = sorted(ladder.get("toplist") or [], key=lambda e: -float(e["elo"]))
    pos = {e.get("userid"): (i + 1, float(e["elo"])) for i, e in enumerate(top)}
    return {u: pos.get(u) for u in userids}


def record_line(fmt: str, line: float, listed: int, ranks: dict, line_dir: Path = LINE_DIR) -> Path:
    line_dir.mkdir(parents=True, exist_ok=True)
    p = line_dir / f"{fmt}.jsonl"
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "format": fmt, "rank": RANK, "line": line,
           "listed": listed, "ours": {u: list(v) if v else None for u, v in ranks.items()}}
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return p


def last_recorded_line(fmt: str, line_dir: Path = LINE_DIR) -> Optional[dict]:
    p = line_dir / f"{fmt}.jsonl"
    if not p.exists():
        return None
    rows = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return json.loads(rows[-1]) if rows else None


# ── 2. our games ─────────────────────────────────────────────────────────────────────────────────────────────
def load_games(path: Path = BENCH, fmt: str = DEFAULT_FORMAT, since: Optional[str] = None,
               arm: Optional[str] = None) -> Dict[Tuple[str, str], List[Game]]:
    """{(arm, account): [(opp, ours, won), …]} — online games of ``fmt`` (by battle tag) that logged both pre-battle
    ratings and a result, from ``since`` (an ISO prefix compare on the UTC timestamp) on. Rows written before the
    second account existed carry no account: they are the first one's."""
    out: Dict[Tuple[str, str], List[Game]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for ln in f:
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("type", "game") != "game" or r.get("note") != "online":
                continue
            if fmt not in str(r.get("battle_tag") or ""):
                continue
            if r.get("result") not in ("ai", "human") or r.get("rating") is None or r.get("opponent_rating") is None:
                continue
            if since and str(r.get("ts", "")) < since:
                continue
            a = r.get("arm") or "?"
            if arm and a != arm:
                continue
            out[(a, r.get("account") or ACCOUNTS[0])].append(
                (float(r["opponent_rating"]), float(r["rating"]), r["result"] == "ai"))
    return dict(out)


def perf(games: List[Game]) -> Tuple[float, float]:
    """The maximum-likelihood Elo R given P(win) = 1 / (1 + 10^((opp - R)/400)), and its standard error (Fisher
    information). All wins / all losses have no finite maximum: the bisection then returns its bound."""
    lo, hi = 600.0, 2800.0
    for _ in range(80):
        mid = (lo + hi) / 2
        g = sum((1.0 if w else 0.0) - 1 / (1 + 10 ** ((o - mid) / 400)) for o, _u, w in games)
        lo, hi = (mid, hi) if g > 0 else (lo, mid)
    r = (lo + hi) / 2
    c = math.log(10) / 400
    info = sum(c * c * (p := 1 / (1 + 10 ** ((o - r) / 400))) * (1 - p) for o, _u, _w in games)
    return r, (1 / math.sqrt(info) if info > 0 else float("nan"))


def summarize(games: Dict[Tuple[str, str], List[Game]], line: Optional[float]) -> List[dict]:
    """One row per (arm, account) plus a '(both)' row per arm with more than one account, most games first."""
    by_arm: Dict[str, List[Game]] = defaultdict(list)
    accts: Dict[str, set] = defaultdict(set)
    rows = []
    for (a, acct), g in games.items():
        by_arm[a] += g
        accts[a].add(acct)
        rows.append(_row(a, acct, g, line))
    for a, g in by_arm.items():
        if len(accts[a]) > 1:
            rows.append(_row(a, "(both)", g, line))
    return sorted(rows, key=lambda r: (-sum(len(v) for (aa, _), v in games.items() if aa == r["arm"]),
                                       r["account"] == "(both)", -r["n"]))


def _row(a: str, acct: str, g: List[Game], line: Optional[float]) -> dict:
    r, se = perf(g)
    wins = sum(1 for *_x, w in g if w)
    return {"arm": a, "account": acct, "n": len(g), "wins": wins, "perf": r, "se": se,
            "opp": sum(o for o, *_y in g) / len(g), "peak": max(u for _o, u, _w in g),
            "at_line": (sum(1 for _o, u, _w in g if u >= line) / len(g)) if line is not None else None}


# ── 3. the random walk ───────────────────────────────────────────────────────────────────────────────────────
def k_factor(elo: float, score: float) -> float:
    """Showdown's ladder K (pokemon-showdown ladders-local.ts; confirmed on our logged rating changes)."""
    if elo < 1200:
        return 10 + (elo - 1000) * 40 / 200 if score < 0.5 else 90 - (elo - 1000) * 40 / 200
    if 1350 < elo <= 1600:
        return 40.0
    return 32.0


def share_above(level: float, line: float, gaps: List[float], n: int = 100_000, seed: int = 0,
                burn: int = 2000) -> float:
    """The share of games the ladder Elo spends at or above ``line`` for a player of performance ``level``: each game
    pairs us with an opponent at our Elo + a logged gap; the result is drawn at ``level``; the Elo moves by K."""
    rng = random.Random(seed)
    elo, hit, cnt = level, 0, 0
    for i in range(n + burn):
        opp = elo + rng.choice(gaps)
        s = 1.0 if rng.random() < 1 / (1 + 10 ** ((opp - level) / 400)) else 0.0
        elo = max(1000.0, elo + k_factor(elo, s) * (s - 1 / (1 + 10 ** ((opp - elo) / 400))))
        if i >= burn:
            cnt += 1
            hit += elo >= line
    return hit / cnt


def level_needed(target: float, line: float, gaps: List[float], n: int = 40_000, seed: int = 1) -> float:
    lo, hi = line - 300.0, line + 500.0
    for _ in range(16):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if share_above(mid, line, gaps, n=n, seed=seed) < target else (lo, mid)
    return (lo + hi) / 2


# ── the report ───────────────────────────────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--format", default=DEFAULT_FORMAT)
    ap.add_argument("--since", default=None, help="UTC ISO prefix, e.g. 2026-10-04T16:42 (the reconnect fix)")
    ap.add_argument("--arm", default=None, help="one arm only")
    ap.add_argument("--min-games", type=int, default=30, help="hide arm rows with fewer games")
    ap.add_argument("--line", type=float, default=None, help="use this line instead of the ladder's")
    ap.add_argument("--no-fetch", action="store_true", help="no network: the last recorded line")
    ap.add_argument("--simulate", action="store_true", help="the share of time above the line per arm level")
    ap.add_argument("--bench", default=str(BENCH))
    a = ap.parse_args(argv)

    line, src = a.line, "--line"
    if line is None and not a.no_fetch:
        try:
            lad = fetch_ladder(a.format)
            line, listed = line_from(lad)
            ranks = standings(lad)
            p = record_line(a.format, line, listed, ranks)
            src = (f"the ladder now (#{RANK} of {listed} listed)" if listed >= RANK
                   else f"the ladder now — only {listed} listed, the LAST listed Elo")
            print(f"THE LINE: Elo {line:.1f} at rank {RANK} — {src}; recorded in {p.relative_to(_REPO)}")
            for u, v in ranks.items():
                print(f"  {u}: " + (f"#{v[0]} at Elo {v[1]:.1f}" if v else "not in the top list now"))
        except Exception as exc:
            print(f"[top500] ladder fetch failed ({exc!r}) — using the last recorded line")
    if line is None:
        last = last_recorded_line(a.format)
        if last:
            line, src = float(last["line"]), f"recorded {last['ts']}"
            print(f"THE LINE: Elo {line:.1f} at rank {RANK} ({src})")
        else:
            print("THE LINE: unknown (no fetch, nothing recorded) — shares above it are skipped")

    games = load_games(Path(a.bench), a.format, a.since, a.arm)
    rows = [r for r in summarize(games, line) if r["n"] >= a.min_games]
    print(f"\nPERFORMANCE RATING per arm / account — {a.format}"
          + (f", since {a.since}" if a.since else "") + f" (≥ {a.min_games} games)")
    print(f"  {'arm':18} {'account':18} {'games':>5}  {'W-L':>9}  {'win':>5}  {'avg opp':>7}  {'level':>11}"
          f"  {'peak':>5}  {'played ≥ line':>13}")
    for r in rows:
        print(f"  {r['arm']:18} {r['account']:18} {r['n']:5d}  {r['wins']:4d}-{r['n'] - r['wins']:<4d}"
              f"  {r['wins'] / r['n'] * 100:4.1f}%  {r['opp']:7.0f}  {r['perf']:5.0f} ± {r['se']:3.0f}"
              f"  {r['peak']:5.0f}  " + (f"{r['at_line'] * 100:12.1f}%" if r["at_line"] is not None else "           —"))
    if not rows:
        print("  (no arm with enough games)")
    if a.simulate and line is not None and rows:
        gaps = [o - u for g in games.values() for o, u, _w in g]
        print(f"\nTHE GOAL — time above the line implied by each level (random walk, {len(gaps)} logged pairings):")
        for r in rows:
            if r["account"] in ("(both)",) or len({k[1] for k in games if k[0] == r["arm"]}) == 1:
                print(f"  {r['arm']:18} level {r['perf']:5.0f} → above the line "
                      f"{share_above(r['perf'], line, gaps) * 100:5.1f}% of games")
        need = {t: level_needed(t, line, gaps) for t in (0.5, 0.8, 0.9)}
        print("  level needed: " + " · ".join(f"{int(t * 100)}% → {v:.0f}" for t, v in need.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

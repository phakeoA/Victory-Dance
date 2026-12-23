"""The top-500 tracker (v_dance/ladder/top500.py): the line from a ladder list, our standings, the bench-log filter,
the performance rating, the shares, the random walk. No network."""
import json
import math
import random

from v_dance.ladder import top500 as T

FMT = T.DEFAULT_FORMAT


def _ladder(elos, ours=None):
    top = [{"userid": f"p{i}", "elo": e} for i, e in enumerate(elos)]
    for uid, e in (ours or {}).items():
        top.append({"userid": uid, "elo": e})
    random.Random(3).shuffle(top)                      # the tracker sorts; the list order must not matter
    return {"toplist": top}


def test_the_line_is_the_elo_at_rank_500_and_falls_back_to_the_last_listed():
    lad = _ladder([2000 - i for i in range(600)])
    assert T.line_from(lad) == (1501.0, 600)            # rank 500 = the 500th highest
    assert T.line_from(_ladder([1700, 1650, 1600])) == (1600.0, 3)
    assert T.line_from({"toplist": []}) == (None, 0)


def test_standings_find_our_accounts():
    lad = _ladder([1900, 1800, 1700], ours={"victoriousdancing": 1750})
    s = T.standings(lad)
    assert s["victoriousdancing"] == (3, 1750.0) and s["encorefn"] is None


def test_the_line_is_recorded_and_read_back(tmp_path):
    T.record_line(FMT, 1613.5, 500, {"victoriousdancing": None, "encorefn": (480, 1620.0)}, line_dir=tmp_path)
    T.record_line(FMT, 1620.0, 500, {}, line_dir=tmp_path)
    last = T.last_recorded_line(FMT, line_dir=tmp_path)
    assert last["line"] == 1620.0 and last["rank"] == 500
    assert T.last_recorded_line("otherformat", line_dir=tmp_path) is None


def test_load_games_keeps_only_rated_online_games_of_the_format(tmp_path):
    rows = [
        {"ts": "2026-10-05T01:00:00Z", "note": "online", "battle_tag": f"battle-{FMT}-1", "result": "ai",
         "rating": 1500, "opponent_rating": 1480, "arm": "g18", "account": "encorefn"},
        {"ts": "2026-10-05T01:01:00Z", "note": "online", "battle_tag": f"battle-{FMT}-2", "result": "human",
         "rating": 1510, "opponent_rating": 1530, "arm": "g18"},                       # no account → the first
        {"ts": "2026-10-05T01:02:00Z", "type": "rating_update", "battle_tag": f"battle-{FMT}-2", "rating": 1510},
        {"ts": "2026-10-05T01:03:00Z", "type": "site_rating", "elo": 1500},
        {"ts": "2026-10-05T01:04:00Z", "note": "local-browser", "battle_tag": f"battle-{FMT}-3", "result": "ai",
         "rating": 1, "opponent_rating": 1},                                          # not the ladder
        {"ts": "2026-10-05T01:05:00Z", "note": "online", "battle_tag": "battle-gen9championsvgc2026regmb-4",
         "result": "ai", "rating": 1500, "opponent_rating": 1500, "arm": "g18"},        # another format
        {"ts": "2026-10-05T01:06:00Z", "note": "online", "battle_tag": f"battle-{FMT}-5", "result": "tie",
         "rating": 1500, "opponent_rating": 1500, "arm": "g18"},                        # no decided result
        {"ts": "2026-10-03T00:00:00Z", "note": "online", "battle_tag": f"battle-{FMT}-6", "result": "ai",
         "rating": 1400, "opponent_rating": 1400, "arm": "d39"},                        # before --since
    ]
    p = tmp_path / "bench.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
    g = T.load_games(p, FMT, since="2026-10-04")
    assert g == {("g18", "encorefn"): [(1480.0, 1500.0, True)], ("g18", "victoriousdancing"): [(1530.0, 1510.0, False)]}
    assert set(T.load_games(p, FMT)) == {("g18", "encorefn"), ("g18", "victoriousdancing"), ("d39", "victoriousdancing")}
    assert set(T.load_games(p, FMT, arm="d39")) == {("d39", "victoriousdancing")}


def test_the_performance_rating_recovers_a_known_level_within_its_error():
    rng = random.Random(7)
    true = 1500.0
    games = []
    for _ in range(4000):
        opp = rng.uniform(1350, 1650)
        games.append((opp, 1500.0, rng.random() < 1 / (1 + 10 ** ((opp - true) / 400))))
    r, se = T.perf(games)
    assert abs(r - true) < 3 * se and 5 < se < 15
    even = [(1500.0, 1500.0, True), (1500.0, 1500.0, False)] * 50
    assert abs(T.perf(even)[0] - 1500.0) < 0.5


def test_summarize_rows_shares_and_the_both_accounts_row():
    games = {("g18", "a"): [(1500.0, 1620.0, True), (1500.0, 1600.0, False)],
             ("g18", "b"): [(1500.0, 1500.0, True)],
             ("d39", "a"): [(1500.0, 1700.0, True)]}
    rows = T.summarize(games, line=1610.0)
    both = next(r for r in rows if r["arm"] == "g18" and r["account"] == "(both)")
    assert both["n"] == 3 and both["wins"] == 2 and math.isclose(both["at_line"], 1 / 3)
    assert both["peak"] == 1620.0
    assert not any(r["arm"] == "d39" and r["account"] == "(both)" for r in rows)   # one account: no '(both)' row
    assert next(r for r in rows if r["arm"] == "g18" and r["account"] == "a")["at_line"] == 0.5
    assert T.summarize(games, line=None)[0]["at_line"] is None


def test_k_factor_is_showdowns():
    assert T.k_factor(1400, 1.0) == 40.0 and T.k_factor(1600, 0.0) == 40.0 and T.k_factor(1601, 1.0) == 32.0
    assert T.k_factor(1300, 1.0) == 32.0
    assert T.k_factor(1100, 1.0) == 70.0 and T.k_factor(1100, 0.0) == 30.0


def test_more_level_means_more_time_above_the_line():
    gaps = [-60.0, -20.0, 0.0, 20.0, 60.0]
    lo = T.share_above(1500, 1610, gaps, n=20_000)
    mid = T.share_above(1610, 1610, gaps, n=20_000)
    hi = T.share_above(1720, 1610, gaps, n=20_000)
    assert lo < mid < hi and lo < 0.1 and hi > 0.85 and 0.3 < mid < 0.7
    need = T.level_needed(0.9, 1610, gaps, n=10_000)
    assert 1640 < need < 1760

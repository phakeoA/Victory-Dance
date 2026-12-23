"""B5b (general-strength plan): the HELD-OUT panel — d39 / g18 pinned to the served team + the held-out exploiter —
its specs, its result group, the per-generation record, the top-3 pick and keep, the CLI parser, the preflight gate
and panel_eval's multi-opponent re-test. Fakes only: no server, no real games."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from v_dance.selfplay import gate as G
from v_dance.selfplay import mp_eval as ME
from v_dance.selfplay.gate import GenConfig, GenerationHistory, GenerationRecord
from v_dance.selfplay.generation import parse_pinned_panel, run_generation
from v_dance.selfplay.league import OpponentLeague
from test_selfplay_generation import _FakeTrainer

POOL = ["teamA", "teamB", "teamC", "Baltimore"]


def test_pinned_members_always_play_their_team_and_the_candidate_plays_its_own():
    specs = ME.build_panel_specs({"d39": "d39.pt", "xh": "xh.pt"}, POOL, 16, own_team="Baltimore",
                                 pins={"d39": "Baltimore"}, prefix=G.HELDOUT_PREFIX, games_per_pairing=4)
    d39 = [s for s in specs if s.kind == "heldout:d39"]
    xh = [s for s in specs if s.kind == "heldout:xh"]
    assert d39 and xh and len(d39) == len(xh)
    assert all(s.team_a == "Baltimore" and s.team_b == "Baltimore" for s in d39)          # the mirror vs d39
    assert all(s.team_a == "Baltimore" and s.team_b != "Baltimore" for s in xh)          # xh on pool teams
    assert sum(s.n for s in d39) == 16 and all(s.opp_ckpt == "d39.pt" for s in d39)
    old = ME.build_panel_specs({"era2": "e.pt"}, POOL, 8)                                # the old panel unchanged
    assert all(s.kind == "panel:era2" for s in old)


def test_eval_with_pool_adds_the_heldout_group_beside_the_old_panel(monkeypatch):
    import v_dance.play.model_io as MIO
    monkeypatch.setattr(MIO, "load_bc_policy", lambda p: None)
    seen = {}

    def submit(payloads, worker_fn=None):
        seen["specs"] = [s for p in payloads for s in p[3]]
        return [{"acc": {"heldout:g18": (3, 4)}, "source": {}} for _ in payloads[:1]]

    res, _src = ME.eval_with_pool("cand.pt", opponents=["random"], team_pool=POOL, battles_per_opponent=4,
                                  team_chooser=None, submit_fn=submit, n_procs=2,
                                  panel={"era2": "e.pt"}, panel_battles=4,
                                  heldout={"g18": "g18.pt", "xh": "xh.pt"}, heldout_battles=4,
                                  heldout_own_team="Baltimore", heldout_pins={"g18": "Baltimore"})
    kinds = {s.kind for s in seen["specs"]}
    assert {"panel:era2", "heldout:g18", "heldout:xh"} <= kinds
    assert all(s.team_a == "Baltimore" for s in seen["specs"] if s.kind.startswith("heldout:"))
    assert not any(s.team_a == "Baltimore" and s.team_b == "Baltimore" for s in seen["specs"]
                   if s.kind == "panel:era2" and "Baltimore" not in (s.team_a, s.team_b))
    assert res["heldout:g18"] == (3, 4) and res["heldout:xh"] == (0, 0)                  # a dropped member reads 0/0


def test_the_record_round_trips_the_heldout_scores():
    r = GenerationRecord(generation=4, n_trajectories=10, scripted_wins=1, scripted_games=2, model_elo=None,
                         verdict="hold", promoted=False, heldout={"d39": (60, 100), "xh": (55, 100)})
    back = GenerationRecord.from_obj(r.to_obj())
    assert back.heldout == {"d39": (60, 100), "xh": (55, 100)}
    old = r.to_obj()
    old.pop("heldout")                                                                  # a pre-B5b resume snapshot
    assert GenerationRecord.from_obj(old).heldout is None


def test_heldout_top_ranks_by_the_pooled_rate():
    h = GenerationHistory()
    for g, sc in enumerate([{"a": (50, 100)}, {"a": (62, 100)}, None, {"a": (62, 120)}, {"a": (58, 100)}]):
        h.add(GenerationRecord(generation=g, n_trajectories=1, scripted_wins=0, scripted_games=0, model_elo=None,
                               verdict="hold", promoted=False, heldout=sc))
    top = G.heldout_top(h)
    assert [g for g, *_ in top] == [1, 4, 3]                                            # 62 % · 58 % · 51.7 %
    assert top[0] == (1, 0.62, 100)
    h.add(GenerationRecord(generation=5, n_trajectories=1, scripted_wins=0, scripted_games=0, model_elo=None,
                           verdict="hold", promoted=False, heldout={"a": (124, 200)}))
    assert [g for g, *_ in G.heldout_top(h)][:2] == [5, 1]                              # a 62 % tie: more games first


def test_run_generation_records_the_heldout_panel_and_keeps_the_top_three():
    ac, league, history = object(), OpponentLeague(latest_path="bc.pt"), GenerationHistory()
    rates = iter([0.50, 0.60, 0.55, 0.40, 0.70])
    kept = []

    def eval_fn(path, prev_best=None):
        r = next(rates)
        return ({"random": (200, 400), "heldout:d39": (round(r * 100), 100), "heldout:xh": (round(r * 100), 100)},
                1000.0)

    fns = dict(collect_fn=lambda a, lg, gen: ([object()] * 10, {"model": 100}),
               save_fn=lambda a, gen: f"gen{gen}.pt", eval_fn=eval_fn, restore_fn=lambda a, p: None)
    reps = [run_generation(ac, _FakeTrainer(), league, history, cfg=GenConfig(warmup_updates=1),
                           heldout_fn=lambda c, g: kept.append(g), **fns) for _ in range(5)]
    assert reps[1]["heldout"] == {"d39": (60, 100), "xh": (60, 100)}
    assert history.records[4].heldout == {"d39": (70, 100), "xh": (70, 100)}
    assert kept == [0, 1, 2, 4]                       # gen 3 (40 %) never entered the top 3
    assert [g for g, *_ in G.heldout_top(history)] == [4, 1, 2]


def test_the_pinned_panel_parser(tmp_path, capsys):
    ck = tmp_path / "g18.pt"
    ck.write_bytes(b"x")
    panel, pins = parse_pinned_panel([f"g18={ck}@Baltimore_Sand_Psy", f"xh={ck}"])
    assert panel == {"g18": str(ck), "xh": str(ck)} and pins == {"g18": "Baltimore_Sand_Psy"}
    for bad in ([f"g18={ck}@"], ["noequals"], [f"g18={tmp_path / 'missing.pt'}"]):
        with pytest.raises(SystemExit):
            parse_pinned_panel(bad)


def test_the_preflight_fails_a_heldout_member_that_played_nothing():
    import types
    from v_dance.selfplay import preflight as PF

    def hist(n, sc):
        h = types.SimpleNamespace(records=[types.SimpleNamespace(
            generation=g, n_trajectories=5, update_stats={"loss": 0.1}, promoted=True, panel=None, hof=None,
            drill=None, heldout=sc) for g in range(n)])
        return {"history": h, "league": None}

    good = {"d39": (2, 4), "xh": (1, 4)}
    problems, *_ = PF.check(hist(3, good), hist(4, good), heldout_names=["d39", "xh"])
    assert not problems, problems
    problems, *_ = PF.check(hist(3, {"d39": (2, 4)}), hist(4, good), heldout_names=["d39", "xh"])
    assert any("held-out panel member xh finished 0 games" in p for p in problems)

"""B5a (general-strength plan, docs/general_strength_plan_2026-10-04.md): every player encodes with the damage numbers
the model DRIVING the decision was trained on — the per-player switch.

Part 1 — pure logic (runs everywhere): the checkpoint stamp / marker, ``load_bc_policy`` stamping the net, every
ActorCritic save carrying the learner's setting (and the resume snapshot), the player's per-decision sync (incl. the
serve bandit's per-battle arm swap), the run flag + its calculator probe, the pinned clones, the per-generation
counts and W/L, the preflight gate.
Part 2 — the real calculator on a parity replay (skips without Node / the npm package): two players with different
numbers in ONE process each get exactly their own vectors, and one player switching models every decision matches
each pure run turn for turn."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from conftest import write_attn_ckpt  # noqa: E402
import v_dance.play.model_io as M  # noqa: E402
from v_dance.encoders import calc_bridge as CB  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]


# ── part 1: the checkpoint's setting ─────────────────────────────────────────────────────────────────────────────
def test_the_stamp_wins_then_the_folder_marker_then_hand_written(tmp_path):
    ck = tmp_path / "battle_base.pt"
    assert M.checkpoint_damage_calc(ck) is False                       # nothing → the hand-written numbers
    (tmp_path / M.DAMAGE_CALC_MARKER).write_text(json.dumps({"damage_calc": True}), encoding="utf-8")
    assert M.checkpoint_damage_calc(ck) is True                        # B3's clones: the folder marker
    assert M.checkpoint_damage_calc(ck, {"damage_calc": False}) is False   # an explicit stamp wins
    assert M.checkpoint_damage_calc(ck, {"damage_calc": True}) is True
    (tmp_path / M.DAMAGE_CALC_MARKER).write_text(json.dumps({"damage_calc": False}), encoding="utf-8")
    assert M.checkpoint_damage_calc(ck) is False
    (tmp_path / M.DAMAGE_CALC_MARKER).write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable damage-calculator marker"):
        M.checkpoint_damage_calc(ck)                                   # never a guess


def test_load_bc_policy_stamps_the_net(tmp_path):
    p = write_attn_ckpt(tmp_path / "battle_base.pt")
    model, _ = M.load_bc_policy(p)
    assert model._damage_calc is False and M.model_uses_calc(model) is False
    (tmp_path / M.DAMAGE_CALC_MARKER).write_text(json.dumps({"damage_calc": True}), encoding="utf-8")
    model, _ = M.load_bc_policy(p)
    assert M.model_uses_calc(model) is True
    from unittest.mock import MagicMock
    assert M.model_uses_calc(MagicMock()) is False                     # only a real True turns it on
    assert M.model_uses_calc(None) is False


def test_every_actor_critic_save_carries_the_learners_setting(tmp_path):
    import torch
    from v_dance.rl.actor_critic import ActorCritic
    start = write_attn_ckpt(tmp_path / "start.pt")
    ac = ActorCritic.from_bc_checkpoint(start)
    assert M.model_uses_calc(ac.policy) is False                       # the start checkpoint's numbers
    ac.policy._damage_calc = True                                      # the run's --damage-calc
    gen = tmp_path / "gen3.pt"
    ac.save(gen, generation=3)
    assert torch.load(gen, weights_only=False)["config"]["damage_calc"] is True
    assert M.model_uses_calc(M.load_bc_policy(gen)[0]) is True         # league snapshot / re-test / serving
    assert M.model_uses_calc(ActorCritic.from_bc_checkpoint(gen).policy) is True   # the mp worker's reload
    assert M.model_uses_calc(ac.inference_copy("cpu").policy) is True  # the asyncio path's collection copy
    # an OFF save stamps False explicitly — a stray folder marker cannot flip it
    sub = tmp_path / "off"
    sub.mkdir()
    (sub / M.DAMAGE_CALC_MARKER).write_text(json.dumps({"damage_calc": True}), encoding="utf-8")
    ac.policy._damage_calc = False
    ac.save(sub / "gen4.pt", generation=4)
    assert M.model_uses_calc(M.load_bc_policy(sub / "gen4.pt")[0]) is False


def test_the_resume_snapshot_keeps_the_learners_setting(tmp_path):
    from v_dance.rl.actor_critic import ActorCritic
    from v_dance.rl.ppo import PPOConfig
    from v_dance.rl.trainer import PPOTrainer, TrainConfig
    from v_dance.selfplay import resume as RS
    from v_dance.selfplay.generation import GenerationHistory
    from v_dance.selfplay.league import OpponentLeague
    ck = write_attn_ckpt(tmp_path / "bc.pt")

    def _pair():
        ac = ActorCritic.from_bc_checkpoint(ck)
        return ac, PPOTrainer(ac, PPOConfig(), TrainConfig(minibatch_size=4), seed=1)

    ac, tr = _pair()
    ac.policy._damage_calc = True
    snap = RS.save_snapshot(tmp_path / "snap_gen0.pt", actor_critic=ac, trainer=tr,
                            league=OpponentLeague(latest_path=str(ck)), history=GenerationHistory())
    ac2, tr2 = _pair()
    assert M.model_uses_calc(ac2.policy) is False
    RS.load_into(snap, actor_critic=ac2, trainer=tr2)
    assert M.model_uses_calc(ac2.policy) is True


# ── part 1: the player's per-decision switch ─────────────────────────────────────────────────────────────────────
def _stub_player(model=None):
    from v_dance.encoders.live_state_encoder import LiveStateEncoder
    from v_dance.play.vgc_base import VGCPlayerBase
    p = types.SimpleNamespace(_encoder=LiveStateEncoder(damage_calc=False), _model=model)
    p.sync = lambda: VGCPlayerBase._sync_damage_calc(p)
    return p


def _net(on):
    return types.SimpleNamespace(_damage_calc=on)


def test_the_player_encodes_with_the_driving_models_numbers():
    from unittest.mock import MagicMock
    p = _stub_player(_net(True))
    p.sync()
    assert p._encoder.damage_calc is True and p._encoder._vod_enc.damage_calc is True   # the splice follows
    p._model = _net(False)
    p.sync()
    assert p._encoder.damage_calc is False and p._encoder._vod_enc.damage_calc is False
    for m in (None, MagicMock(), types.SimpleNamespace()):           # scripted / a fake / an unstamped net
        p._encoder.set_damage_calc(True)
        p._model = m
        p.sync()
        assert p._encoder.damage_calc is False
    from v_dance.play.vgc_base import VGCPlayerBase
    VGCPlayerBase._sync_damage_calc(types.SimpleNamespace(_model=_net(True)))       # no encoder: a no-op
    VGCPlayerBase._sync_damage_calc(types.SimpleNamespace(_encoder=object(), _model=_net(True)))   # a stub encoder


def test_the_bandits_per_battle_arm_swap_carries_the_numbers():
    from v_dance.play.serve_bandit import arm_scope
    p = _stub_player(_net(False))                                     # the default stack: an OFF net (g18)
    for k in ("_model_heads", "_team_chooser", "_tc_vocab", "_tc_cfg", "_temperature", "_top_p", "_rng",
              "_arm_name", "_adapt_rules"):
        setattr(p, k, None)
    on_bundle = {"name": "bundle_arm", "model": _net(True), "heads": None, "chooser": None, "vocab": None,
                 "cfg": None, "tau": 0.0, "top_p": 1.0, "tp_tie_eps": None, "adapt_rules": False, "rng": None}
    p._arm_resolver = lambda tag: on_bundle if tag == "battle-on" else None
    with arm_scope(p, "battle-on"):
        p.sync()
        assert p._encoder.damage_calc is True                          # this battle's arm: the calculator
    p.sync()
    assert p._encoder.damage_calc is False                             # restored with the model
    with arm_scope(p, "battle-other"):                                 # unbound tag → the default stack
        p.sync()
        assert p._encoder.damage_calc is False


# ── part 1: the run flag, the pins, the counts ───────────────────────────────────────────────────────────────────
def test_the_learner_flag_and_its_calculator_probe(tmp_path, capsys):
    from v_dance.rl.actor_critic import ActorCritic
    from v_dance.selfplay.generation import apply_learner_damage_calc
    ac = ActorCritic.from_bc_checkpoint(write_attn_ckpt(tmp_path / "g18.pt"))
    assert apply_learner_damage_calc(ac, None) is False                # no flag: the start checkpoint's numbers
    assert apply_learner_damage_calc(ac, True, probe=lambda: "0.12.0") is True
    assert M.model_uses_calc(ac.policy) is True
    assert "OFFICIAL CALCULATOR (@smogon/calc 0.12.0)" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:                               # ON without a working calculator: refuse
        apply_learner_damage_calc(ac, True, probe=lambda: None)
    assert e.value.code == 2
    assert apply_learner_damage_calc(ac, False, resumed=True) is False
    assert "CHANGES the learner's damage numbers" in capsys.readouterr().err


def test_split_clone_pins():
    from v_dance.selfplay.generation import split_clone_pins
    paths, pins = split_clone_pins(["a/clone.pt", "b/g18.pt@Baltimore_Sand_Psy", "c/x.pt@T1+T2"])
    assert paths == ["a/clone.pt", "b/g18.pt", "c/x.pt"]
    assert pins == {"b/g18.pt": ("Baltimore_Sand_Psy",), "c/x.pt": ("T1", "T2")}
    with pytest.raises(ValueError):
        split_clone_pins(["d/y.pt@"])
    assert split_clone_pins(None) == ([], {})


def test_a_pinned_clone_plays_only_its_teams():
    from v_dance.selfplay.league import OpponentLeague
    import numpy as np_
    lg = OpponentLeague(latest_path="x", clones=("b/g18.pt",), clone_teams={"b/g18.pt": ("Baltimore_Sand_Psy",)})
    rng = np_.random.default_rng(0)
    assert {lg.opponent_team(("clone", "b/g18.pt"), f"team{i}", rng) for i in range(20)} == {"Baltimore_Sand_Psy"}


def test_calc_counts_since_a_snapshot_and_the_log_line():
    CB.COUNTS.clear()
    CB.COUNTS.update({"encodes_one_pass": 5, "bands": 100})
    snap = CB.snapshot()
    CB.COUNTS.update({"encodes_one_pass": 3, "encodes_two_pass": 2, "bands": 40, "band_fallbacks": 2,
                      "band_no_identity": 1})
    d = CB.since(snap)
    assert d == {"encodes_one_pass": 3, "encodes_two_pass": 2, "bands": 40, "band_fallbacks": 2, "band_no_identity": 1}
    assert CB.kept_share(d) == pytest.approx(2 / 40)
    line = CB.summary(d)
    assert line.startswith("damage calc: 5 encodes") and "kept hand-written 5.00%" in line
    assert CB.summary({}) == "" and CB.kept_share({}) == 0.0
    assert CB.kept_share({"band_unavailable": 10}) == 1.0              # no calculator at all = everything kept
    CB.COUNTS.clear()


def test_worker_results_merge_the_calc_counts_and_the_per_opponent_wl():
    from v_dance.selfplay import mp_collect as MP
    a = MP.WorkerResult(n_games=3, calc_stats={"bands": 10, "encodes_one_pass": 2},
                        opp_wl={"clone:x/ck_g18/battle_base.pt": [2, 3]})
    b = MP.WorkerResult(n_games=4, calc_stats={"bands": 5, "band_fallbacks": 1},
                        opp_wl={"clone:x/ck_g18/battle_base.pt": [1, 3], "scripted:random": [1, 1]})
    m = MP.merge_results([a, None, b])
    assert m.calc_stats == {"bands": 15, "encodes_one_pass": 2, "band_fallbacks": 1}
    assert m.opp_wl == {"clone:x/ck_g18/battle_base.pt": [3, 6], "scripted:random": [1, 1]}
    assert MP.opp_wl_line(m.opp_wl) == "vs opponents: ck_g18 3/6 (50.0 %) · random 1/1 (100.0 %)"
    assert MP.opp_wl_line({}) == ""


def test_the_preflight_fails_a_learner_whose_calculator_never_ran():
    from v_dance.selfplay import preflight as PF

    class _H:
        def __init__(self, n):
            self.records = [types.SimpleNamespace(generation=g, n_trajectories=5, update_stats={"loss": 0.1},
                                                  promoted=True, panel=None, hof=None, drill=None)
                            for g in range(n)]

    def _res(n, calc):
        return {"history": _H(n), "league": None, "damage_calc": True, "calc": calc}

    ok = [{"generation": g, "encodes_two_pass": 50, "bands": 900} for g in range(3)]
    problems, _w, _p = PF.check(_res(3, ok), _res(4, ok + [{"generation": 3, "encodes_one_pass": 40, "bands": 700}]))
    assert not [p for p in problems if "calculator" in p], problems
    bad = [{"generation": 0}, {"generation": 1, "encodes_unavailable": 7}, {"generation": 2, "encodes_one_pass": 9,
                                                                            "bands": 100, "band_fallbacks": 5}]
    problems, _w, _p = PF.check(_res(3, bad), _res(4, ok + ok[:1]))
    txt = " | ".join(problems)
    assert "counted no calculator encode" in txt and "found NO calculator" in txt and "kept the hand-written" in txt
    off = {"history": _H(3), "league": None, "damage_calc": False, "calc": bad}
    problems, _w, _p = PF.check(off, {"history": _H(4), "league": None})
    assert not [p for p in problems if "calculator" in p]              # an OFF learner is not checked


# ── part 2: the real calculator, two players in one process ──────────────────────────────────────────────────────
_CLEAN = "Gen9ChampionsVGC2026RegMA-2026-04-20-stevenhevgc-speedyturtle87.html"   # test_encoder_damage_calc's


@pytest.fixture(scope="module")
def clean_log():
    pytest.importorskip("poke_env")
    from v_dance.encoders import damage_calc as DC
    if not DC.DamageCalc().installed:
        pytest.skip("Node or tools/damage_calc's npm package is not installed (run `npm ci` there)")
    hit = next((_REPO / "data" / "vods").rglob(_CLEAN), None)
    if hit is None:
        pytest.skip(f"parity fixture {_CLEAN} not on disk")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from v_dance.parser.vod_parser.replay_parser import extract_log_from_html
    return extract_log_from_html(hit.read_text(encoding="utf-8"))


def _pure(log, on):
    import _parity_harness as H
    from v_dance.encoders.live_state_encoder import LiveStateEncoder
    return H.live_vectors_per_turn(log, H.player_usernames(log)["p1"], LiveStateEncoder(damage_calc=on))


class _TwoPlayers:
    """Two players' encoders in ONE process: both encode every turn, in alternating order."""

    def __init__(self, a, b):
        self.a, self.b, self.out_a, self.out_b, self.n = a, b, [], [], 0

    def encode(self, battle, opp_snapshot=None):
        order = ((self.a, self.out_a), (self.b, self.out_b))
        for enc, sink in (order if self.n % 2 == 0 else order[::-1]):
            sink.append(enc.encode(battle, opp_snapshot=opp_snapshot).copy())
        self.n += 1
        return self.out_a[-1]


class _SwitchingModels:
    """One player whose driving model alternates ON / OFF every decision (the bandit's per-battle swap)."""

    def __init__(self, enc):
        self.enc, self.n = enc, 0

    def encode(self, battle, opp_snapshot=None):
        self.enc.set_damage_calc(self.n % 2 == 0)
        self.n += 1
        return self.enc.encode(battle, opp_snapshot=opp_snapshot)


def test_two_players_in_one_process_each_get_their_own_numbers(clean_log):
    import _parity_harness as H
    from v_dance.encoders.live_state_encoder import LiveStateEncoder
    on, off = _pure(clean_log, True), _pure(clean_log, False)
    both = _TwoPlayers(LiveStateEncoder(damage_calc=True), LiveStateEncoder(damage_calc=False))
    H.live_vectors_per_turn(clean_log, H.player_usernames(clean_log)["p1"], both)
    turns = list(on)
    assert len(both.out_a) == len(turns) == len(both.out_b) and len(turns) > 3
    assert any(np.abs(on[t] - off[t]).max() > 1e-6 for t in turns)    # the two numbers really differ here
    for i, t in enumerate(turns):
        np.testing.assert_array_equal(both.out_a[i], on[t])
        np.testing.assert_array_equal(both.out_b[i], off[t])


def test_one_player_switching_models_every_decision_matches_each_pure_run(clean_log):
    import _parity_harness as H
    from v_dance.encoders.live_state_encoder import LiveStateEncoder
    on, off = _pure(clean_log, True), _pure(clean_log, False)
    mixed = H.live_vectors_per_turn(clean_log, H.player_usernames(clean_log)["p1"],
                                    _SwitchingModels(LiveStateEncoder(damage_calc=False)))
    for i, t in enumerate(on):
        np.testing.assert_array_equal(mixed[t], on[t] if i % 2 == 0 else off[t])

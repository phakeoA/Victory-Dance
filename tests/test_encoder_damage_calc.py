"""The official damage calculator behind the encoders' damage-band channels (general-strength plan B2 part 2,
docs/general_strength_plan_2026-10-04.md; v_dance/encoders/calc_bridge.py).

Part 1 — pure logic (runs everywhere, CI included): the calculator's view of a mon, the Mega forme view, the field,
the HP canonicalisation that lets the cache hit, the fraction of the REAL current HP, the Mega forme lookup.
Part 2 — the real calculator on the parity replays (skips without Node / the npm package): the switch changes ONLY
the damage-band channels (and the Mega preview's band max), live and offline ask the calculator the SAME questions,
two passes from a cold cache equal one warm pass, and with no calculator the switch writes the hand-written bands
(counted)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from v_dance.encoders import calc_bridge as CB
from v_dance.encoders import damage_calc as DC

# ── part 1: pure logic ─────────────────────────────────────────────────────────────────────────────────────────────


class _Enum:
    def __init__(self, name):
        self.name = name


def test_identity_describes_the_current_forme_and_drops_noise():
    d = CB.identity("Tyranitar-Mega", "megastone", "Sand Stream", {"atk": 1, "def": 0, "accuracy": -1, "evasion": 2},
                    _Enum("BRN"), {"hp": 192.4, "atk": 201, "def": 170.6, "spa": 0, "spd": 140, "spe": 135},
                    allies_fainted=2)
    assert d == {"species": "tyranitarmega", "ability": "sandstream", "boosts": {"atk": 1}, "status": "brn",
                 "stats": {"hp": 192, "atk": 201, "def": 171, "spd": 140, "spe": 135}, "allies_fainted": 2}
    assert CB.identity("", "leftovers", "x") is None
    assert CB.identity(None) is None
    assert CB.identity("rillaboom", "unknown_item", None, None, "fnt")["species"] == "rillaboom"
    assert "item" not in CB.identity("rillaboom", "unknown_item")
    assert "status" not in CB.identity("rillaboom", status="fnt")


def test_a_mega_forme_view_moves_species_ability_and_stats():
    base = CB.identity("tyranitar", "tyranitarite", "sandstream", {"atk": 1},
                       stats={"hp": 192, "atk": 171, "def": 130, "spa": 103, "spd": 120, "spe": 124})
    view = {"forme": "Tyranitar-Mega", "ability": "sandstream",
            "delta": {"hp": 0.0, "atk": 30.0, "def": 40.0, "spa": 0.0, "spd": 20.0, "spe": 10.0}}
    m = CB.forme_identity(base, view)
    assert m["species"] == "tyranitarmega" and "item" not in m and m["boosts"] == {"atk": 1}
    assert m["stats"] == {"hp": 192, "atk": 201, "def": 170, "spa": 103, "spd": 140, "spe": 134}
    assert CB.forme_identity(None, view) is None and CB.forme_identity(base, None) is None


def test_the_field_maps_the_encoders_tokens():
    f = CB.field("SANDSTORM", "PSYCHIC_TERRAIN", gravity=True, wonder_room=False, reflect=True, light_screen=False,
                 auras=frozenset({"fairyaura", "aurabreak"}))
    assert f == {"weather": "sandstorm", "terrain": "psychicterrain", "gravity": True, "def": {"reflect": True},
                 "fairy_aura": True, "aura_break": True}
    assert CB.field(None, None) == {}


def test_hp_is_canonicalised_so_the_cache_hits_across_turns():
    a = CB.identity("rillaboom")
    d = CB.identity("tyranitar")
    q1 = CB.band_query(a, 0.42, "woodhammer", d, 0.37, {})
    q2 = CB.band_query(a, 0.95, "woodhammer", d, 0.81, {})
    assert q1 == q2 and "hp_frac" not in q1["a"] and "hp_frac" not in q1["d"]       # HP does not change the damage
    fang = CB.band_query(a, 1.0, "superfang", d, 0.37, {})
    assert fang["d"]["hp_frac"] == 0.37                                                # … unless the move reads it
    erupt = CB.band_query(a, 0.42, "eruption", d, 1.0, {})
    assert erupt["a"]["hp_frac"] == 0.42
    blaze = CB.identity("charizard", ability="blaze")
    lo = CB.band_query(blaze, 0.2, "flamethrower", d, 1.0, {})
    hi = CB.band_query(blaze, 0.9, "flamethrower", d, 1.0, {})
    assert lo["a"]["hp_frac"] <= 1 / 3 and "hp_frac" not in hi["a"]                  # a pinch: only the threshold
    assert CB.band_query(blaze, 0.1, "flamethrower", d, 1.0, {}) == lo
    scale = CB.identity("dragonite", ability="multiscale")
    assert "hp_frac" not in CB.band_query(a, 1.0, "icebeam", scale, 1.0, {})["d"]
    assert CB.band_query(a, 1.0, "icebeam", scale, 0.6, {})["d"]["hp_frac"] == 0.5    # full / not full only
    assert CB.band_query(None, 1.0, "tackle", d, 1.0, {}) is None
    assert CB.band_query(a, 1.0, "", d, 1.0, {}) is None


def test_the_fraction_uses_the_real_current_hp():
    assert CB.fraction((50, 60, 200, 200), 1.0) == (0.25, 0.3)
    lo, hi = CB.fraction((50, 60, 200, 200), 0.5)                 # asked at full, defender really at half
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.6)
    assert CB.fraction((300, 400, 200, 200), 1.0) == (1.0, 1.0)


def test_no_session_means_every_hook_is_off():
    assert not CB.active()
    assert CB.band(CB.identity("a"), 1.0, "tackle", CB.identity("b"), 1.0, {}) is None


def test_the_switch_defaults_off_and_reads_the_environment(monkeypatch):
    monkeypatch.delenv("VD_ENCODER_DAMAGE_CALC", raising=False)
    assert CB.enabled_by_default() is False
    monkeypatch.setenv("VD_ENCODER_DAMAGE_CALC", "1")
    assert CB.enabled_by_default() is True
    from v_dance.encoders.state_encoder import VodStateEncoder
    assert VodStateEncoder().damage_calc is True and VodStateEncoder(damage_calc=False).damage_calc is False
    monkeypatch.setenv("VD_ENCODER_DAMAGE_CALC", "0")
    assert VodStateEncoder().damage_calc is False


def test_the_training_cache_key_separates_calculator_encodings(monkeypatch, tmp_path):
    # B3 trap: the band channels change VALUES in the same dims, so an OFF cache read by an ON run (or the reverse)
    # would silently train on the wrong numbers — the switch + the pinned calculator version must be in the key,
    # and the OFF text must stay byte-identical (no existing cache invalidated)
    from v_dance.training.encoded_cache import fingerprint_key_text, folder_fingerprint
    (tmp_path / "a.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.delenv("VD_ENCODER_DAMAGE_CALC", raising=False)
    off_text, off_fp = fingerprint_key_text(), folder_fingerprint(str(tmp_path))
    assert off_text.endswith("terrain_v19d=False")
    monkeypatch.setenv("VD_ENCODER_DAMAGE_CALC", "1")
    on_text, on_fp = fingerprint_key_text(), folder_fingerprint(str(tmp_path))
    assert on_text == off_text + f";damage_calc={DC.pinned_version()}"
    assert on_fp != off_fp
    assert DC.pinned_version() == "0.12.0"


def test_mega_forme_id_live_names_the_forme_poke_env_hides():
    pytest.importorskip("poke_env")
    from v_dance.encoders.live_state_encoder import mega_forme_id_live
    dex = {"tyranitar": {"name": "Tyranitar", "baseStats": {"hp": 100, "atk": 134}},
           "tyranitarmega": {"name": "Tyranitar-Mega", "forme": "Mega", "baseSpecies": "Tyranitar",
                             "baseStats": {"hp": 100, "atk": 164}},
           "garchompmegaz": {"name": "Garchomp-Mega-Z", "forme": "Mega-Z", "baseSpecies": "Garchomp",
                             "baseStats": {"hp": 108, "atk": 150}}}

    class Mon:
        def __init__(self, base, stats, transformed=False):
            self.base_species, self.species, self.base_stats, self.transformed = base, base, stats, transformed

    assert mega_forme_id_live(Mon("tyranitar", {"hp": 100, "atk": 164}), dex) == "tyranitarmega"
    assert mega_forme_id_live(Mon("garchomp", {"hp": 108, "atk": 150}), dex) == "garchompmegaz"
    assert mega_forme_id_live(Mon("tyranitar", {"hp": 100, "atk": 134}), dex) is None          # not mega'd
    assert mega_forme_id_live(Mon("tyranitar", {"hp": 100, "atk": 164}, transformed=True), dex) is None


# ── part 2: the real calculator on the parity replays ──────────────────────────────────────────────────────────────

_REPO = Path(__file__).resolve().parents[1]
_CLEAN = "Gen9ChampionsVGC2026RegMA-2026-04-20-stevenhevgc-speedyturtle87.html"


def _calc_or_skip():
    pytest.importorskip("poke_env")
    if not DC.DamageCalc().installed:
        pytest.skip("Node or tools/damage_calc's npm package is not installed (run `npm ci` there)")


@pytest.fixture(scope="module")
def clean_log():
    _calc_or_skip()
    hit = next((_REPO / "data" / "vods").rglob(_CLEAN), None)
    if hit is None:
        pytest.skip(f"parity fixture {_CLEAN} not on disk")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from v_dance.parser.vod_parser.replay_parser import extract_log_from_html
    return extract_log_from_html(hit.read_text(encoding="utf-8"))


def _band_channels():
    from v_dance.encoders.action_codec import _MOVE_BLOCK_REL
    from v_dance.encoders.encoder_layout import (MEGA_PREVIEW_FEATURES, MEGA_PREVIEW_MON_FEATURES,
                                                 MEGA_PREVIEW_PER_MOVE, MOVE_FEATURES, NUM_MOVES, POKEMON_FEATURES,
                                                 _MV_BAND_MAX)
    lo0, lo1 = _MV_BAND_MAX[0] - 1, _MV_BAND_MAX[1] - 1           # each band = (min, max) per enemy
    main, preview = set(), set()
    for slot in range(12):
        base = slot * POKEMON_FEATURES
        for m in range(NUM_MOVES):
            mb = base + _MOVE_BLOCK_REL + m * MOVE_FEATURES
            main |= {mb + lo0, mb + _MV_BAND_MAX[0], mb + lo1, mb + _MV_BAND_MAX[1]}
        mp = base + POKEMON_FEATURES - 4 - MEGA_PREVIEW_FEATURES + MEGA_PREVIEW_MON_FEATURES
        for m in range(NUM_MOVES):
            pb = mp + m * MEGA_PREVIEW_PER_MOVE
            preview |= {pb + 1, pb + 4, pb + 6, pb + 8}
    return main, preview


def _vectors(log, path, on):
    import _parity_harness as H
    from v_dance.encoders.live_state_encoder import LiveStateEncoder
    from v_dance.encoders.state_encoder import VodStateEncoder
    if path == "live":
        return H.live_vectors_per_turn(log, H.player_usernames(log)["p1"], LiveStateEncoder(damage_calc=on))
    return H.offline_vectors_per_turn(log, "p1", VodStateEncoder(damage_calc=on))


@pytest.mark.parametrize("path", ["live", "offline"])
def test_the_switch_changes_only_the_damage_band_channels(clean_log, path):
    main, preview = _band_channels()
    CB.COUNTS.clear()
    off, on = _vectors(clean_log, path, False), _vectors(clean_log, path, True)
    changed = set()
    for t in off:
        changed |= set(np.nonzero(np.abs(off[t] - on[t]) > 1e-6)[0].tolist())
    assert changed, "the calculator changed nothing — is the switch reaching the encoder?"
    assert changed <= (main | preview), sorted(changed - main - preview)[:10]
    assert changed & main and changed & preview      # the Mega preview re-runs the writer → it asks too
    assert CB.COUNTS["bands"] > 0 and CB.COUNTS["band_fallbacks"] == 0, dict(CB.COUNTS)
    for t in on:                                     # still fractions of the current HP
        v = on[t][sorted(main)]
        assert (v >= 0.0).all() and (v <= 1.0).all()


def test_live_and_offline_ask_the_calculator_the_same_questions(clean_log):
    DC._reset_for_tests()
    try:
        _vectors(clean_log, "live", True)
        calc = DC.get_damage_calc()
        calls = calc.counts["calls"]
        CB.COUNTS.clear()
        _vectors(clean_log, "offline", True)
        assert calc.counts["calls"] == calls, "the offline encoder asked a question the live encoder never asked"
        assert CB.COUNTS["encodes_two_pass"] == 0 and CB.COUNTS["band_fallbacks"] == 0, dict(CB.COUNTS)
    finally:
        DC._reset_for_tests()


def test_two_passes_from_a_cold_cache_equal_one_warm_pass(clean_log):
    DC._reset_for_tests()
    try:
        CB.COUNTS.clear()
        cold = _vectors(clean_log, "live", True)
        assert CB.COUNTS["encodes_two_pass"] > 0
        CB.COUNTS.clear()
        warm = _vectors(clean_log, "live", True)
        assert CB.COUNTS["encodes_two_pass"] == 0 and CB.COUNTS["encodes_one_pass"] == len(warm)
        for t in cold:
            np.testing.assert_array_equal(cold[t], warm[t])
    finally:
        DC._reset_for_tests()


def test_no_calculator_writes_the_hand_written_bands_and_counts_it(clean_log, monkeypatch):
    off = _vectors(clean_log, "live", False)
    monkeypatch.setattr(DC, "get_damage_calc", lambda: None)
    CB.COUNTS.clear()
    on = _vectors(clean_log, "live", True)
    for t in off:
        np.testing.assert_array_equal(off[t], on[t])
    assert CB.COUNTS["encodes_unavailable"] == len(on)

"""The damage-calculator sidecar + its Python client (general-strength plan B2,
docs/general_strength_plan_2026-10-04.md).

Part 1 drives the client against a FAKE sidecar (plain Python speaking the same JSON-lines protocol), so the plumbing
— ordering, the cache, the fraction semantics, timeouts, crashes, the disable rule, the counted fallbacks — is tested
everywhere, CI included. Part 2 runs the REAL calculator (@smogon/calc in tools/damage_calc) and skips where Node or
the npm package is missing (`npm ci` in tools/damage_calc installs it)."""
import json
import subprocess
import sys
import time

import pytest

from v_dance.encoders import damage_calc as DC

# ── part 1: the client against a fake sidecar ─────────────────────────────────────────────────────────────────────

FAKE = r'''
import json, sys, time
sys.stdout.write(json.dumps({"ready": True, "calc": "fake", "gen": 0}) + "\n")
sys.stdout.flush()
for line in sys.stdin:
    req = json.loads(line)
    out, err = [], 0
    for q in req["q"]:
        mode = q.get("mode")
        if mode == "hang":
            time.sleep(60)
        if mode == "die":
            sys.exit(3)
        if mode == "null":
            out.append(None)
            err += 1
            continue
        out.append(q["raw"])
    sys.stdout.write(json.dumps({"id": req["id"], "r": out, "err": err, "first_err": "fake" if err else None}) + "\n")
    sys.stdout.flush()
'''


@pytest.fixture
def fake(tmp_path):
    script = tmp_path / "fake_sidecar.py"
    script.write_text(FAKE, encoding="utf-8")
    made = []

    def make(**kw):
        c = DC.DamageCalc([sys.executable, "-u", str(script)], **kw)
        made.append(c)
        return c

    yield make
    for c in made:
        c.close()


def test_answers_keep_their_order_and_repeats_come_from_the_cache(fake):
    c = fake()
    qs = [{"raw": [10, 20, 100, 100]}, {"raw": [0, 0, 50, 100]}, {"raw": [30, 60, 100, 100]}]
    assert c.query(qs) == [(10, 20, 100, 100), (0, 0, 50, 100), (30, 60, 100, 100)]
    assert c.counts["calls"] == 1
    assert c.query(list(reversed(qs))) == [(30, 60, 100, 100), (0, 0, 50, 100), (10, 20, 100, 100)]
    assert c.counts["calls"] == 1 and c.counts["cache_hits"] == 3
    assert c.version == "fake"


def test_duplicates_in_one_batch_are_answered_once_each_place(fake):
    c = fake()
    q = {"raw": [1, 2, 3, 4]}
    assert c.query([q, dict(q), q]) == [(1, 2, 3, 4)] * 3
    assert c.counts["calls"] == 1 and c.counts["answered"] == 3


def test_band_is_a_fraction_of_current_hp_clamped():
    assert DC.band((30, 120, 100, 200)) == (0.3, 1.0)
    lo, hi = DC.band((10, 25, 50, 200))
    assert lo == pytest.approx(0.2) and hi == pytest.approx(0.5)
    assert DC.band((0, 0, 0, 175)) == (0.0, 0.0)
    assert DC.band(None) is None


def test_query_key_is_canonical():
    assert DC.query_key({"b": 1, "a": {"y": 2, "x": 1}}) == DC.query_key({"a": {"x": 1, "y": 2}, "b": 1})


def test_a_null_answer_is_a_counted_fallback_and_never_cached(fake):
    c = fake()
    assert c.query([{"mode": "null"}, {"raw": [1, 2, 10, 10]}]) == [None, (1, 2, 10, 10)]
    s = c.stats()
    assert s["fallbacks"] == 1 and s["query_errors"] == 1 and s["first_error"] == "fake"
    c.query([{"mode": "null"}])
    assert c.counts["calls"] == 2


def test_a_hang_times_out_answers_none_and_the_next_batch_restarts(fake):
    c = fake(timeout_s=1.0)
    t0 = time.time()
    assert c.query([{"mode": "hang"}, {"raw": [1, 1, 1, 1]}]) == [None, None]
    assert time.time() - t0 < 15
    assert c.counts["timeouts"] == 1 and not c.disabled
    assert c.query([{"raw": [5, 6, 7, 8]}]) == [(5, 6, 7, 8)]
    assert c.counts["starts"] == 2


def test_a_crash_answers_none_and_the_next_batch_restarts(fake):
    c = fake()
    t0 = time.time()
    assert c.query([{"mode": "die"}]) == [None]
    assert time.time() - t0 < 8               # the dead pipe is seen at once, not after the 10 s timeout
    assert c.counts["crashes"] == 1
    assert c.query([{"raw": [1, 2, 3, 4]}]) == [(1, 2, 3, 4)]


def test_repeated_failures_disable_it_and_every_miss_is_counted(fake):
    c = fake(max_failures=2)
    c.query([{"mode": "die"}])
    c.query([{"mode": "die"}])
    assert c.disabled
    starts = c.counts["starts"]
    assert c.query([{"raw": [1, 1, 1, 1]}]) == [None]
    assert c.counts["starts"] == starts       # no new process once disabled
    assert c.counts["disabled_queries"] == 1 and c.counts["fallbacks"] == 3


def test_a_sidecar_that_never_reports_ready_is_a_start_failure():
    c = DC.DamageCalc([sys.executable, "-c", "import time; time.sleep(30)"], start_timeout_s=1.0)
    try:
        assert c.query([{"raw": [1, 1, 1, 1]}]) == [None]
        assert c.counts["start_failures"] == 1 and c.counts["fallbacks"] == 1
    finally:
        c.close()


def test_close_stops_the_process(fake):
    c = fake()
    c.query([{"raw": [1, 1, 1, 1]}])
    proc = c._proc
    c.close()
    assert proc.poll() is not None


def test_not_installed_answers_none_without_a_process(monkeypatch):
    monkeypatch.setattr(DC, "find_node", lambda: None)
    c = DC.DamageCalc()
    assert not c.installed and c.disabled
    assert c.query([{"raw": [1, 1, 1, 1]}]) == [None]
    assert c.counts["starts"] == 0 and c.counts["fallbacks"] == 1


def test_the_switch_or_a_missing_install_gives_no_calculator(monkeypatch):
    DC._reset_for_tests()
    try:
        monkeypatch.setenv("VD_DAMAGE_CALC", "0")
        assert DC.get_damage_calc() is None
        monkeypatch.setenv("VD_DAMAGE_CALC", "1")
        monkeypatch.setattr(DC, "find_node", lambda: None)
        assert DC.get_damage_calc() is None
    finally:
        DC._reset_for_tests()


# ── part 2: the real calculator ────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def calc():
    c = DC.DamageCalc()
    if not c.installed:
        pytest.skip("Node or tools/damage_calc's npm package is not installed (run `npm ci` there)")
    yield c
    c.close()


def mon(species, **kw):
    return dict(species=species, **kw)


def q(a, d, move, **field):
    return {"a": a, "d": d, "move": move, "f": field}


def test_the_pinned_calculator_version_is_what_runs(calc):
    calc.query([q(mon("Tyranitar-Mega"), mon("Rillaboom"), "rockslide")])
    pinned = json.loads((DC.CALC_DIR / "package.json").read_text(encoding="utf-8"))["dependencies"]["@smogon/calc"]
    assert calc.version == pinned


def test_a_ground_type_is_immune_to_electro_shot(calc):
    (b,) = calc.bands([q(mon("Archaludon", ability="stamina"), mon("Excadrill", item="focussash"), "electroshot",
                         weather="RAINDANCE")])
    assert b == (0.0, 0.0)


def test_aerilate_double_edge_ohkos_sneasler(calc):
    (r,) = calc.query([q(mon("Salamence-Mega", item="salamencite", ability="aerilate"), mon("Sneasler"),
                         "doubleedge")])
    assert r[0] > r[2]                       # even the low roll exceeds Sneasler's HP
    assert DC.band(r) == (1.0, 1.0)


def test_champions_stats_are_level_50_with_stat_points(calc):
    (r,) = calc.query([q(mon("Tyranitar-Mega"), mon("Salamence", nature="Timid", evs={"hp": 2, "spa": 32, "spe": 32}),
                         "rockslide")])
    assert r[3] == 172                       # the pinned Showdown's maxhp for this set (check_stat_parity.js)


def test_the_encoders_raw_stats_override_the_spread_and_survive_the_clone(calc):
    # calculate() runs on CLONES of both mons — the override must reach the copy, not only the object we built
    # (the first build reported the right max HP while the damage silently used the species' default stats)
    atk = mon("Tyranitar-Mega")
    soft = mon("Rillaboom", stats={"hp": 300, "atk": 150, "def": 100, "spa": 70, "spd": 100, "spe": 100})
    hard = mon("Rillaboom", stats={"hp": 300, "atk": 150, "def": 200, "spa": 70, "spd": 100, "spe": 100})
    default = mon("Rillaboom")
    r_soft, r_hard, r_default = calc.query([q(atk, soft, "rockslide"), q(atk, hard, "rockslide"),
                                            q(atk, default, "rockslide")])
    assert r_soft[3] == 300 and r_hard[3] == 300
    assert r_hard[1] < r_soft[1]
    assert r_soft != r_default                # Def 100 (override) vs the species' own Def at 0 stat points
    strong = mon("Tyranitar-Mega", stats={"hp": 200, "atk": 400, "def": 150, "spa": 100, "spd": 150, "spe": 100})
    (r_strong,) = calc.query([q(strong, soft, "rockslide")])
    assert r_strong[1] > r_soft[1]            # the attacker's override reaches the copy too


def test_current_hp_sets_the_fraction_not_the_damage(calc):
    full, half = calc.query([q(mon("Tyranitar-Mega"), mon("Rillaboom"), "rockslide"),
                             q(mon("Tyranitar-Mega"), mon("Rillaboom", hp_frac=0.5), "rockslide")])
    assert half[2] == round(full[3] * 0.5) and half[0] == full[0] and half[1] == full[1]
    assert DC.band(half)[0] == pytest.approx(min(1.0, full[0] / half[2]))


def test_a_fainted_defender_takes_nothing(calc):
    (r,) = calc.query([q(mon("Tyranitar-Mega"), mon("Rillaboom", hp_frac=0.0), "rockslide")])
    assert r[:3] == (0, 0, 0) and r[3] > 0
    assert DC.band(r) == (0.0, 0.0)


def test_stance_change_cosmetic_formes_and_simple_resolve(calc):
    res = calc.query([
        q(mon("Aegislash"), mon("Indeedee-F"), "shadowball"),
        q(mon("Tyranitar-Mega"), mon("Aegislash"), "crunch"),
        q(mon("Vivillon-Marine"), mon("Tyranitar"), "hurricane"),
        q(mon("Tyranitar", ability="simple"), mon("Rillaboom"), "rockslide"),
    ])
    assert all(r is not None for r in res), calc.stats()


def test_a_multi_hit_band_spans_the_fewest_to_the_most_hits(calc):
    plain, link = calc.query([q(mon("Rillaboom"), mon("Tyranitar"), "bulletseed"),
                              q(mon("Rillaboom", ability="skilllink"), mon("Tyranitar"), "bulletseed")])
    # plain = 2 hits at the low roll .. 5 hits at the high; Skill Link = 5 hits at both ends — so the high ends match
    # and Skill Link's low end is exactly 5/2 of the plain 2-hit low end (a single hit's rolls round unevenly at this
    # size, so a ratio-of-rolls check would be wrong)
    assert link[1] == plain[1]
    assert link[0] * 2 == plain[0] * 5


def test_ids_and_display_names_agree(calc):
    a, b = calc.query([
        q(mon("tyranitarmega", item="tyranitarite", ability="sandstream"), mon("rillaboom", ability="grassysurge"),
          "rockslide", weather="SANDSTORM"),
        q(mon("Tyranitar-Mega", item="Tyranitarite", ability="Sand Stream"), mon("Rillaboom", ability="Grassy Surge"),
          "Rock Slide", weather="sand"),
    ])
    assert a is not None and a == b


def test_the_encoders_field_tokens_take_effect(calc):
    plain, psy, sand, open_air = calc.query([
        q(mon("Indeedee-F"), mon("Corviknight"), "psychic"),
        q(mon("Indeedee-F"), mon("Corviknight"), "psychic", terrain="PSYCHIC_TERRAIN"),
        q(mon("Indeedee-F"), mon("Tyranitar"), "dazzlinggleam", weather="SANDSTORM"),
        q(mon("Indeedee-F"), mon("Tyranitar"), "dazzlinggleam"),
    ])
    assert psy[1] > plain[1]                  # Psychic Terrain powers up a grounded user's Psychic move
    assert sand[1] < open_air[1]              # sand gives a Rock type 1.5x Sp. Def


def test_an_unknown_species_answers_none_without_spoiling_its_batch(calc):
    before = calc.counts["query_errors"]
    bad, good = calc.query([q(mon("Missingno-Prime"), mon("Tyranitar"), "tackle"),
                            q(mon("Tyranitar-Mega"), mon("Rillaboom"), "rockslide")])
    assert bad is None and good is not None
    assert calc.counts["query_errors"] == before + 1


def test_stats_match_the_pinned_showdown():
    node = DC.find_node()
    ps = DC._REPO / "pokemon-showdown" / "dist" / "sim"
    team = DC._REPO / "teams" / "Champions" / "M-C" / "Baltimore_Sand_Psy"
    if not (node and DC.PACKAGE.exists() and ps.exists() and team.exists()):
        pytest.skip("needs Node, the npm package, the built local Showdown and the Baltimore team")
    r = subprocess.run([node, str(DC.CALC_DIR / "check_stat_parity.js")], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=180, cwd=str(DC._REPO / "pokemon-showdown"))
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert "formes match" in r.stdout

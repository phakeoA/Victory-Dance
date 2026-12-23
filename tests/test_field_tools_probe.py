"""The Trick + terrain re-set probe (v_dance/eval/field_tools_probe.py): the sheet's move order, the replay's turn
snapshots (terrain owner, chosen switch-ins vs replacements, moves), the bench order, the action decode, the
per-label tally and the probability of a play. No recorder files, no checkpoints."""
import numpy as np
import pytest

from v_dance.eval import field_tools_probe as P

SHEET = """Salamence @ Salamencite
Ability: Intimidate
- Hyper Voice
- Draco Meteor
- Flamethrower
- Protect

Indeedee @ Choice Scarf
Ability: Psychic Surge
- Expanding Force
- Mystical Fire
- Trick
- Protect

Tyranitar @ Tyranitarite
- Rock Slide
- Knock Off
- Low Kick
- Protect
"""

LOG = "\n".join([
    "|player|p1|VictoriousDancing|1|1500",
    "|player|p2|Opp|2|1500",
    "|switch|p1a: Salamence|Salamence, L50|100/100",
    "|switch|p1b: Indeedee|Indeedee-F, L50|100/100",
    "|-fieldstart|move: Psychic Terrain|[from] ability: Psychic Surge|[of] p1b: Indeedee",
    "|switch|p2a: Rillaboom|Rillaboom, L50|100/100",
    "|switch|p2b: Pelipper|Pelipper, L50|100/100",
    "|turn|1",
    "|move|p1b: Indeedee|Trick|p2b: Pelipper",
    "|move|p1a: Salamence|Draco Meteor|p2a: Rillaboom",
    "|turn|2",
    "|switch|p1b: Tyranitar|Tyranitar, L50|100/100",              # a CHOSEN switch (start of turn 2)
    "|switch|p2a: Rillaboom|Rillaboom, L50|100/100",
    "|-fieldstart|move: Grassy Terrain|[from] ability: Grassy Surge|[of] p2a: Rillaboom",
    "|move|p1a: Salamence|Protect|p1a: Salamence",
    "|faint|p1b: Tyranitar",
    "|switch|p1b: Indeedee|Indeedee-F, L50|50/100",               # a REPLACEMENT after the faint (not chosen)
    "|turn|3",
    "|-fieldend|move: Grassy Terrain",
    "|turn|4",
])


def test_the_sheet_gives_our_move_order():
    m = P.sheet_moves(SHEET)
    assert list(m) == ["salamence", "indeedee", "tyranitar"]
    assert m["indeedee"] == ["expandingforce", "mysticalfire", "trick", "protect"]


def test_turn_snapshots_track_terrain_owner_switches_and_moves():
    s = P.field_snapshots(LOG, {"victoriousdancing"})
    assert s["side"] == "p1"
    t1, t2, t3, t4 = (s["turns"][n] for n in (1, 2, 3, 4))
    assert t1["active"] == {0: "salamence", 1: "indeedee"}
    assert (t1["terrain"], t1["terrain_owner"]) == ("psychic", "ours")
    assert t1["moved"] == {1: "trick", 0: "dracometeor"}
    assert t2["came_in"] == {1: "tyranitar"}                      # the replacement after the faint is NOT a choice
    assert t2["moved"] == {0: "protect"}
    assert (t3["terrain"], t3["terrain_owner"]) == ("grassy", "theirs")
    assert t3["active"] == {0: "salamence", 1: "indeedee"} and t3["our_fainted"] == {"tyranitar"}
    assert t4["terrain"] is None and t4["terrain_owner"] is None
    assert s["seen"] == {"salamence", "indeedee", "tyranitar"}
    assert P.field_snapshots(LOG, {"nobody"}) is None


TEAM = ["salamence", "sneasler", "indeedee", "tyranitar", "corviknight", "excadrill"]


def test_the_bench_is_brought_off_field_alive_in_team_order():
    four = {"tyranitar", "indeedee", "corviknight", "excadrill"}
    assert P.bench_order(TEAM, four, {0: "tyranitar", 1: "excadrill"}, set()) == ["indeedee", "corviknight"]
    assert P.bench_order(TEAM, four, {0: "tyranitar", 1: None}, {"indeedee"}) == ["corviknight", "excadrill"]


def test_the_brought_four_come_from_the_replay_and_a_wrong_record_is_never_trusted():
    seen4 = {"tyranitar", "indeedee", "corviknight", "excadrill"}
    assert P.brought_set(TEAM, [0, 1, 2, 3], seen4) == seen4               # the replay wins over a wrong record
    assert P.brought_set(TEAM, [3, 2, 4, 5], {"tyranitar", "indeedee"}) == seen4   # a record that agrees fills in
    assert P.brought_set(TEAM, [0, 1, 2, 3], {"tyranitar", "excadrill"}) is None   # disagrees, incomplete: skip
    assert P.brought_set(TEAM, None, {"tyranitar"}) is None


def test_decode_maps_actions_to_moves_and_switch_ins():
    moves = P.sheet_moves(SHEET)
    bench = ["tyranitar"]
    assert P.decode(7, "indeedee", moves, bench) == ("move", "trick")          # move 3 at foe B
    assert P.decode(0, "salamence", moves, bench) == ("move", "hypervoice")
    assert P.decode(12, "indeedee", moves, bench) == ("switch", "tyranitar")
    assert P.decode(13, "indeedee", moves, bench) is None                      # no second bench mon
    assert P.decode(-1, "indeedee", moves, bench) is None


class _Net:
    """A fake battle net: fixed logits per head."""

    def __init__(self, l0, l1):
        import torch
        self.out = ({"our_a": torch.tensor([l0]), "our_b": torch.tensor([l1])},)

    def __call__(self, x):
        import torch
        n = x.shape[0]
        return ({k: v.repeat(n, 1) for k, v in self.out[0].items()},)


def test_play_probability_one_slot_and_either_slot():
    pytest.importorskip("torch")
    l0 = np.zeros(16)
    l1 = np.zeros(16)
    l1[6] = np.log(3.0)                                                        # trick at foe A: 3x the others
    mask = [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0]                    # 4 legal: 0, 6, 7, 12
    rows = [{"state": np.zeros(4, np.float32), "masks": [mask, mask], "play": {1: [6, 7]}},
            {"state": np.zeros(4, np.float32), "masks": [mask, mask], "play": {0: [12], 1: [12]}}]
    p, a = P.play_probs(_Net(l0, l1), ("our_a", "our_b"), rows)
    assert p[0] == pytest.approx((3 + 1) / (3 + 1 + 1 + 1)) and a[0]          # argmax = trick at foe A
    p0, p1 = 1 / 4, 1 / 6                                                      # the switch: slot 0 uniform, slot 1 under the trick bias
    assert p[1] == pytest.approx(1 - (1 - p0) * (1 - p1)) and not a[1]


def test_the_tally_averages_per_label():
    rows = [{"label": "trick:turn1", "recorded": True}, {"label": "trick:turn1", "recorded": False},
            {"label": "reset:theirs", "recorded": False}]
    t = P.Tally(["g18"])
    t.add(rows, {"g18": (np.array([0.5, 0.1, 0.2]), np.array([True, False, False]))})
    tab = {r["label"]: r for r in t.table()}
    assert tab["trick:turn1"]["n"] == 2 and tab["trick:turn1"]["recorded"] == 0.5
    assert tab["trick:turn1"]["g18:p"] == pytest.approx(0.3) and tab["trick:turn1"]["g18:argmax"] == 0.5
    assert tab["reset:theirs"]["g18:p"] == pytest.approx(0.2) and tab["out:theirs"]["n"] == 0

"""TRICK + TERRAIN RE-SET PROBE (2026-10-05; the USER's 10-04 notes: "the undervalue of trick and choice scarf from
indeedee" and "indeedee to recontest terrain"; the 10-04 leak review: Trick in 1.7 % of games, Indeedee re-set the
terrain within 2 turns 9.7 % of the times it was lost).

Like ``mega_hold_probe``: every checkpoint is asked about the SAME real ladder positions — the ladder recorder's
states + legal masks (``artifacts/ladder_rl/<fmt>/*.jsonl``) joined to their replays (``data/vods/Type_C``) — no
games are played. Only games on ``--team`` (Baltimore_Sand_Psy: its sheet gives our move order) are used.

  TRICK      every TURN decision where our Indeedee is on the field and Trick is legal (its Choice Scarf: Trick is
             legal only before Indeedee locks into a move) → P(Trick) for its slot; ``trick:turn1`` / ``trick:later``
  RE-SET     every TURN decision where Indeedee is alive on our BENCH and a switch to it is legal →
             P(either slot switches Indeedee in) = 1 − (1 − p0)(1 − p1), by the field at the start of the turn:
               ``reset:theirs``  THEIR terrain is up (not Psychic — re-setting theirs is the play)
               ``reset:none``    no terrain (ours ended) — a switch-in re-sets ours too
               ``control:ours``  OUR Psychic Terrain is up — nothing to re-set (the baseline)
  OUT        ``out:theirs`` — their terrain is up and Indeedee is ON the field: P(its slot switches out), the first
             half of a re-set (it must leave and come back)

Per label: n, the recorded rate (what the served arms played) and, per checkpoint, the mean probability (masked
softmax at tau 1 over the recorded legal mask; the slots' heads read independently, as the unconditioned forward
does) and the share of decisions whose ARGMAX is the play (what a tau-0 serve does). Descriptive, read-only.

CODEC CHECK (the measurement first): the action → move / switch-in mapping is rebuilt from the team sheet (move
order) and the team order (bench = brought, not on the field, not fainted). Before reporting, every recorded TURN
action is decoded and compared with the replay: the move that slot used that turn / the mon that came in. Below
``--min-codec`` (95 %) the probe REFUSES to report (exit 2).

DAMAGE NUMBERS: the recorded states carry the numbers the SERVED arms encoded with — so far always the hand-written
ones. A checkpoint trained on the calculator (``model_io.model_uses_calc``) answers off-distribution here: its
columns are marked ``*`` (re-encode the replays with the calculator before comparing such a net).

    .venv/Scripts/python.exe -X utf8 -m v_dance.eval.field_tools_probe --ckpt d39=<battle ckpt> --ckpt g18=<…>
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from v_dance.eval.mega_hold_probe import _id, _sp, iter_recorded_games

_REPO = Path(__file__).resolve().parents[2]
SWITCH_OFFSET, N_TARGETS, MON = 12, 3, "indeedee"
TERRAINS = {"electricterrain": "electric", "grassyterrain": "grassy", "mistyterrain": "misty",
            "psychicterrain": "psychic"}
LABELS = ("trick:turn1", "trick:later", "reset:theirs", "reset:none", "control:ours", "out:theirs")


# ── the team sheet ───────────────────────────────────────────────────────────────────────────────────────────
def sheet_moves(paste: str) -> Dict[str, List[str]]:
    """{species id: [move ids in sheet order]} — the order poke-env (and so the live encoder's action codec) sees
    our own moves in."""
    out: Dict[str, List[str]] = {}
    for block in re.split(r"\n\s*\n", paste.strip()):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        head = lines[0].split("@")[0].strip()
        head = re.sub(r"\s*\((?:M|F)\)\s*$", "", head)
        m = re.search(r"\(([^)]+)\)", head)                       # 'Nickname (Species)'
        species = _id(m.group(1) if m else head)
        out[species] = [_id(ln[1:]) for ln in lines if ln.startswith("-")][:4]
    return out


# ── the replay, turn by turn ─────────────────────────────────────────────────────────────────────────────────
def field_snapshots(text: str, our_ids: set) -> Optional[dict]:
    """The board at the START of every turn + what each of our positions did DURING it:
    ``{"side": "p1", "turns": {N: {"active": {0: sp, 1: sp}, "our_fainted": set, "terrain": kind|None,
    "terrain_owner": "ours"|"theirs"|None, "moved": {0: move id}, "came_in": {0: sp}}}}``. ``came_in`` = the first
    mon to switch into that position during the turn before anything fainted there (a CHOSEN switch; a replacement
    after a faint and a drag are not). None when our side is not found."""
    lines = text.splitlines()
    side = None
    for ln in lines:
        m = re.match(r"\|player\|(p[12])\|([^|]*)\|", ln)
        if m and _id(m.group(2)) in our_ids:
            side = m.group(1)
            break
    if side is None:
        return None
    active: Dict[str, str] = {}
    our_fainted: set = set()
    terrain, owner = None, None
    last_mover_side = None
    turns: Dict[int, dict] = {}
    cur: Optional[dict] = None
    fainted_pos: set = set()
    seen: set = set()
    for ln in lines:
        p = ln.split("|")
        if len(p) < 2:
            continue
        k = p[1]
        if k == "turn" and len(p) > 2:
            n = int(re.sub(r"\D", "", p[2]) or 0)
            cur = {"active": {0: active.get(side + "a"), 1: active.get(side + "b")},
                   "our_fainted": set(our_fainted), "terrain": terrain,
                   "terrain_owner": (None if terrain is None else ("ours" if owner == side else "theirs")),
                   "moved": {}, "came_in": {}}
            turns[n] = cur
            fainted_pos = set()
        elif k == "switch" and len(p) > 3:
            pos = p[2][:3]
            sp = _sp(p[3])
            if cur is not None and pos.startswith(side) and pos not in fainted_pos:
                slot = 0 if pos.endswith("a") else 1
                cur["came_in"].setdefault(slot, sp)
            active[pos] = sp
            if pos.startswith(side):
                seen.add(sp)
        elif k == "drag" and len(p) > 3:
            pos = p[2][:3]
            active[pos] = _sp(p[3])
            if pos.startswith(side):
                seen.add(active[pos])
            if cur is not None and pos.startswith(side):
                cur["came_in"].setdefault(0 if pos.endswith("a") else 1, None)   # forced in: not our choice
        elif k == "faint" and len(p) > 2:
            pos = p[2][:3]
            if pos.startswith(side) and pos in active:
                our_fainted.add(active[pos])
            fainted_pos.add(pos)
            active.pop(pos, None)
        elif k == "move" and len(p) > 3:
            pos = p[2][:3]
            last_mover_side = pos[:2]
            if cur is not None and pos.startswith(side) and "[from]" not in ln:
                cur["moved"].setdefault(0 if pos.endswith("a") else 1, _id(p[3]))
        elif k == "-fieldstart" and len(p) > 2:
            kind = TERRAINS.get(_id(p[2].replace("move:", "")))
            if kind:
                m = re.search(r"\[of\]\s*(p[12])", ln)
                terrain, owner = kind, (m.group(1) if m else last_mover_side)
        elif k == "-fieldend" and len(p) > 2:
            if TERRAINS.get(_id(p[2].replace("move:", ""))):
                terrain, owner = None, None
    return {"side": side, "turns": turns, "seen": seen}


def bench_order(own_team: List[str], brought: set, active: Dict[int, Optional[str]], fainted: set) -> List[str]:
    """The encoder's bench (switch actions 12..15): brought, not on the field, not fainted, in TEAM order."""
    on_field = {s for s in active.values() if s}
    return [s for s in own_team if s in brought and s not in on_field and s not in fainted][:4]


def brought_set(team: List[str], tp_bring, seen: set) -> Optional[set]:
    """Our four from the REPLAY when all four took the field; else the recorder's ``tp_bring`` (team indices) if it
    agrees with every mon the replay shows (2026-10-05: in many recorded games ``tp_bring`` is NOT what was brought —
    it broke 29 % of the switch decodes); else None (the game is skipped)."""
    if len(seen) >= 4:
        return set(seen)
    meta = {team[i] for i in (tp_bring or []) if isinstance(i, int) and 0 <= i < len(team)}
    return meta if len(meta) == 4 and seen <= meta else None


def decode(action: int, species: Optional[str], moves: Dict[str, List[str]], bench: List[str]):
    """('move', move id) / ('switch', species) / None for one recorded action of the slot holding ``species``."""
    if action is None or action < 0:
        return None
    if action >= SWITCH_OFFSET:
        i = action - SWITCH_OFFSET
        return ("switch", bench[i]) if i < len(bench) else None
    mv = moves.get(species or "") or []
    m = action // N_TARGETS
    return ("move", mv[m]) if m < len(mv) else None


# ── the decisions ────────────────────────────────────────────────────────────────────────────────────────────
def iter_rows(rl_dir: Path, replay_dir: Path, our_ids: set, moves: Dict[str, List[str]], team: List[str],
              c: collections.Counter, arms=None):
    """Yield every labelled decision (module docstring), game by game (a state is 25 KB: never all held at
    once); the codec check's tallies accumulate in ``c``."""
    files = {}
    for f in Path(replay_dir).glob("*.html"):
        m = re.search(r"(battle-gen9[a-z0-9]+-\d+)", f.name)
        if m:
            files[m.group(1)] = f
    trick = moves.get(MON, []).index("trick") if "trick" in moves.get(MON, []) else None
    for meta, trans in iter_recorded_games(rl_dir, MON):
        c["games"] += 1
        if [_id(s) for s in meta.get("own_team") or []] != team:
            c["other_team"] += 1
            continue
        arm = (meta.get("sampling") or {}).get("arm")
        if arms and arm not in arms:
            continue
        f = files.get("-".join((meta.get("battle_id") or "").lstrip(">").split("-")[:3]))
        if f is None:
            c["no_replay"] += 1
            continue
        snaps = field_snapshots(f.read_text(encoding="utf-8", errors="replace"), our_ids)
        if snaps is None:
            c["side_not_found"] += 1
            continue
        brought = brought_set(team, meta.get("tp_bring"), snaps["seen"])
        if brought is None:
            c["brought_unknown"] += 1
            continue
        c["games_used"] += 1
        for t in trans:
            if t.get("decision_type", "turn") != "turn":
                continue
            snap = snaps["turns"].get(int(t.get("turn", -1)))
            if snap is None:
                c["turn_not_in_replay"] += 1
                continue
            bench = bench_order(team, brought, snap["active"], snap["our_fainted"])
            masks = [list(t.get("mask_s0") or []), list(t.get("mask_s1") or [])]
            acts = [t.get("action_s0"), t.get("action_s1")]
            for s in (0, 1):                                   # the codec check
                d = decode(acts[s], snap["active"].get(s), moves, bench)
                if d is None:
                    continue
                kind, what = d
                if kind == "switch" and s in snap["came_in"] and snap["came_in"][s] is not None:
                    c["codec_switch"] += 1
                    c["codec_switch_ok"] += snap["came_in"][s] == what
                elif kind == "move" and s in snap["moved"]:
                    c["codec_move"] += 1
                    c["codec_move_ok"] += snap["moved"][s] == what
            state = None
            for s in (0, 1):                                   # TRICK
                if snap["active"].get(s) != MON or trick is None:
                    continue
                idx = [trick * N_TARGETS + k for k in range(N_TARGETS)
                       if trick * N_TARGETS + k < len(masks[s]) and masks[s][trick * N_TARGETS + k]]
                if not idx:
                    continue
                state = state if state is not None else np.asarray(t["state"], np.float32)
                yield ({"label": "trick:turn1" if int(t["turn"]) == 1 else "trick:later", "state": state,
                             "masks": masks, "play": {s: idx}, "recorded": acts[s] in idx, "arm": arm})
            in_bench = MON in bench
            sw = SWITCH_OFFSET + bench.index(MON) if in_bench else None
            play = {s: [sw] for s in (0, 1) if in_bench and sw < len(masks[s]) and masks[s][sw]}
            if play:                                           # RE-SET (or its control)
                owner, kind = snap["terrain_owner"], snap["terrain"]
                label = ("reset:none" if kind is None else "control:ours" if owner == "ours"
                         else None if kind == "psychic" else "reset:theirs")
                if label:
                    state = state if state is not None else np.asarray(t["state"], np.float32)
                    yield ({"label": label, "state": state, "masks": masks, "play": play, "any": True,
                                 "recorded": any(acts[s] in v for s, v in play.items()), "arm": arm})
            if snap["terrain_owner"] == "theirs" and snap["terrain"] != "psychic":   # OUT
                for s in (0, 1):
                    if snap["active"].get(s) != MON:
                        continue
                    out = [i for i in range(SWITCH_OFFSET, len(masks[s])) if masks[s][i]]
                    if out:
                        state = state if state is not None else np.asarray(t["state"], np.float32)
                        yield ({"label": "out:theirs", "state": state, "masks": masks, "play": {s: out},
                                     "recorded": acts[s] in out, "arm": arm})


def play_probs(model, head_names, rows: List[dict], batch: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """(P(the play), argmax is the play) per row for one battle checkpoint — masked softmax at tau 1 per slot; a
    two-slot play ('any') = 1 − Π(1 − p_slot), its argmax = either slot's."""
    import torch
    p_out, a_out = np.zeros(len(rows)), np.zeros(len(rows), bool)
    for s0 in range(0, len(rows), batch):
        chunk = rows[s0:s0 + batch]
        x = torch.as_tensor(np.stack([r["state"] for r in chunk]))
        with torch.no_grad():
            out = model(x)[0]
        for i, r in enumerate(chunk):
            miss, hit = 1.0, False
            for s, idx in r["play"].items():
                head = head_names[s] if head_names else s
                logits = (out[head] if isinstance(out, dict) else out[s])[i].detach().cpu().numpy().astype(np.float64)
                legal = np.asarray(r["masks"][s], bool)[:len(logits)]
                z = np.where(legal, logits, -np.inf)
                z = np.exp(z - z[legal].max())
                pr = z / z.sum()
                miss *= 1.0 - float(pr[idx].sum())
                hit = hit or int(np.argmax(np.where(legal, logits, -np.inf))) in idx
            p_out[s0 + i], a_out[s0 + i] = 1.0 - miss, hit
    return p_out, a_out


class Tally:
    """Per label: n, the recorded count and, per checkpoint, the summed P and argmax hits — filled batch by batch."""

    def __init__(self, names):
        self.n = collections.Counter()
        self.rec = collections.Counter()
        self.p = {n: collections.Counter() for n in names}
        self.a = {n: collections.Counter() for n in names}

    def add(self, rows: List[dict], results: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> None:
        for i, r in enumerate(rows):
            self.n[r["label"]] += 1
            self.rec[r["label"]] += bool(r["recorded"])
            for name, (p, a) in results.items():
                self.p[name][r["label"]] += float(p[i])
                self.a[name][r["label"]] += bool(a[i])

    def table(self) -> List[dict]:
        out = []
        for lab in LABELS:
            n = self.n[lab]
            row = {"label": lab, "n": n}
            if n:
                row["recorded"] = self.rec[lab] / n
                for name in self.p:
                    row[f"{name}:p"], row[f"{name}:argmax"] = self.p[name][lab] / n, self.a[name][lab] / n
            out.append(row)
        return out


def summarize(rows: List[dict], results: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> List[dict]:
    t = Tally(list(results))
    t.add(rows, results)
    return t.table()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", default=[], metavar="NAME=BATTLE_CKPT")
    ap.add_argument("--fmt", default="gen9championsvgc2026regmc")
    ap.add_argument("--team", default="Baltimore_Sand_Psy")
    ap.add_argument("--arms", nargs="+", default=None, help="only games served by these arms")
    ap.add_argument("--accounts", nargs="+", default=["VictoriousDancing", "EncoreFN"])
    ap.add_argument("--min-codec", type=float, default=0.95)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if not a.ckpt:
        ap.error("at least one --ckpt NAME=PATH")
    import torch
    torch.set_num_threads(2)
    import v_dance.play.run_local_battle as R
    from v_dance.play import model_io as M
    paste = Path(R.resolve_team_path(a.team)).read_text(encoding="utf-8")
    moves = sheet_moves(paste)
    team = list(moves)
    if MON not in moves or "trick" not in moves[MON]:
        print(f"[probe] the team {a.team} has no Indeedee with Trick — nothing to probe")
        return 2
    nets, marks = {}, {}
    for spec in a.ckpt:
        name, _, path = spec.partition("=")
        model, heads = M.load_bc_policy(path, "cpu")
        marks[name] = "*" if M.model_uses_calc(model) else ""
        nets[name] = (model, heads)
    dims = {int(m.state_dim) for m, _ in nets.values()}
    if len(dims) != 1:
        print(f"[probe] the checkpoints take different state layouts {sorted(dims)} — probe them separately")
        return 2
    dim = dims.pop()
    names = list(nets)
    tally, c, buf, skipped = Tally(names), collections.Counter(), [], 0

    def flush():
        tally.add(buf, {n: play_probs(m, h, buf) for n, (m, h) in nets.items()})
        buf.clear()

    for row in iter_rows(_REPO / "artifacts" / "ladder_rl" / a.fmt, _REPO / "data" / "vods" / "Type_C",
                         {_id(x) for x in a.accounts}, moves, team, c, set(a.arms) if a.arms else None):
        if len(row["state"]) != dim:                     # recorded in an older layout (mega_hold_probe: STATE LAYOUT)
            skipped += 1
            continue
        buf.append(row)
        if len(buf) >= 1024:
            flush()
    if buf:
        flush()
    sw = c.get("codec_switch_ok", 0) / max(1, c.get("codec_switch", 0))
    mv = c.get("codec_move_ok", 0) / max(1, c.get("codec_move", 0))
    print(f"[probe] {c.get('games_used', 0)} games on {a.team} (of {c.get('games', 0)} with Indeedee; other team "
          f"{c.get('other_team', 0)}, no replay {c.get('no_replay', 0)}, brought four unknown {c.get('brought_unknown', 0)}); "
          f"{sum(tally.n.values())} labelled decisions"
          + (f" ({skipped} in another state layout skipped)" if skipped else ""))
    print(f"[probe] CODEC CHECK: recorded switches → the replay's switch-in {c.get('codec_switch_ok', 0)}/"
          f"{c.get('codec_switch', 0)} ({sw:.1%}) · recorded moves → the replay's move {c.get('codec_move_ok', 0)}/"
          f"{c.get('codec_move', 0)} ({mv:.1%})")
    if min(sw, mv) < a.min_codec or not c.get("codec_switch") or not c.get("codec_move"):
        print(f"[probe] REFUSED: the action → move / switch-in mapping does not reproduce the replays (< "
              f"{a.min_codec:.0%}) — the probabilities would be about the wrong actions")
        return 2
    table = tally.table()
    print(f"\n  {'situation':14} {'n':>6} {'recorded':>9}  " + "  ".join(f"{n + marks[n]:>18}" for n in names))
    print(f"  {'':14} {'':>6} {'':>9}  " + "  ".join(f"{'P · argmax':>18}" for _ in names))
    for r in table:
        if not r["n"]:
            print(f"  {r['label']:14} {0:6d}")
            continue
        print(f"  {r['label']:14} {r['n']:6d} {r['recorded'] * 100:8.1f}%  "
              + "  ".join(f"{r[n + ':p'] * 100:7.1f}% · {r[n + ':argmax'] * 100:5.1f}%" for n in names))
    if any(marks.values()):
        print("  * trained on the damage CALCULATOR — these recorded states carry the hand-written numbers "
              "(off-distribution for it)")
    if a.json:
        Path(a.json).write_text(json.dumps({"counts": c, "table": table}, indent=1), encoding="utf-8")
        print(f"[probe] -> {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

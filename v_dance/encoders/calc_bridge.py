"""The encoders' bridge to the official damage calculator (general-strength plan B2 part 2,
``docs/general_strength_plan_2026-10-04.md``).

SAME INPUTS, BETTER NUMBERS. With an encoder's ``damage_calc`` switch on, every per-move damage band — (min, max) as a
fraction of the defender's CURRENT HP, the existing channels, the layout unchanged — comes from ``@smogon/calc``
(the engine Showdex uses; Champions = its generation 0; reached through ``damage_calc``) instead of the hand-written
``battle_mechanics._damage_band``. The gating stays the encoders' own: an empty slot, an ability immunity or a
priority block still writes 0 without asking. The Mega preview re-runs the same move writer, so its band max comes
from the calculator too, each Mega forme asked about as its own species.

TWO PASSES PER STATE (``encode_with_calc``): pass 1 answers every band it finds in the client's cache and writes the
hand-written value for the rest while recording them; when anything was missing, ONE batch asks the sidecar and
pass 2 re-encodes from the now-warm cache. Both encoders are side-effect free, so pass 2 is exact. Queries carry HP
at full (or a canonical value) unless the damage itself depends on it, so the cache hits across turns; the fraction
then uses the real current HP.

OFF (the default — the constructor switch, else ``VD_ENCODER_DAMAGE_CALC``) nothing here runs: no session is open,
every hook returns None and the encoders write exactly what they wrote before. A band the calculator cannot answer
keeps the hand-written value and is COUNTED in ``COUNTS`` — never silent.
"""
from __future__ import annotations

import collections
import os
import re
import threading
from typing import Callable, Optional, Tuple

from v_dance.encoders import damage_calc as _DC

COUNTS: "collections.Counter[str]" = collections.Counter()
#   encodes_one_pass · encodes_two_pass · encodes_unavailable — per top-level encode with the switch on
#   bands · band_fallbacks (asked, unanswered: the hand-written value stayed) · band_no_identity (an attacker or
#   defender the bridge could not describe, e.g. a transformed mon) · band_unavailable (no calculator in this process)
#   — counted on the FINAL pass of each encode only

_TLS = threading.local()
_NON_ALNUM = re.compile(r"[^a-z0-9]")
_BOOST_KEYS = ("atk", "def", "spa", "spd", "spe")
_STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")
_STATUS = frozenset({"brn", "par", "psn", "tox", "slp", "frz"})
_ITEM_PLACEHOLDERS = frozenset({"megastone", "unknownitem"})
# the damage of these depends on the TARGET's current HP (asked with it, to the 1 %)
_TARGET_HP_MOVES = frozenset({"superfang", "ruination", "naturesmadness", "hardpress", "crushgrip", "wringout",
                              "endeavor"})
# … and of these on the USER's current HP
_USER_HP_MOVES = frozenset({"eruption", "waterspout", "dragonenergy", "flail", "reversal", "finalgambit"})
# a defender ability that only cares whether its HP is FULL
_FULL_HP_ABILITIES = frozenset({"multiscale", "shadowshield", "terashell"})
# an attacker ability that only cares whether its HP is at or under a threshold
_PINCH_ABILITIES = {"blaze": 1 / 3, "torrent": 1 / 3, "overgrow": 1 / 3, "swarm": 1 / 3, "defeatist": 1 / 2}
_AURA_FLAGS = {"fairyaura": "fairy_aura", "darkaura": "dark_aura", "aurabreak": "aura_break"}


def _id(x) -> str:
    """A Showdown-style id ('Tyranitar-Mega' → 'tyranitarmega'); poke-env enums by their name (Status.BRN → 'brn')."""
    if x is None:
        return ""
    if not isinstance(x, str):
        name = getattr(x, "name", None)
        x = name if isinstance(name, str) else str(x)
    return _NON_ALNUM.sub("", x.lower())


def enabled_by_default() -> bool:
    """The encoders' default for the switch: ``VD_ENCODER_DAMAGE_CALC`` = 1 / on / true / yes (else OFF)."""
    return os.environ.get("VD_ENCODER_DAMAGE_CALC", "").strip().lower() in ("1", "on", "true", "yes")


def active() -> bool:
    """Whether a calculator session is open on this thread (an encoder with the switch on is encoding)."""
    return getattr(_TLS, "session", None) is not None


def identity(species, item=None, ability=None, boosts=None, status=None, stats=None,
             allies_fainted=0) -> Optional[dict]:
    """The calculator's view of a mon: the CURRENT forme's species, the ACTIVE item and ability (after Magic Room /
    Klutz / Embargo — the encoders resolve those), stat stages, major status, the encoder's RAW (unboosted) stat
    estimates and, for an attacker, its fainted allies (Supreme Overlord / Last Respects). None when there is no
    species to name (an unrevealed stub, a transformed mon)."""
    sp = _id(species)
    if not sp:
        return None
    d = {"species": sp}
    it = _id(item)
    if it and it not in _ITEM_PLACEHOLDERS:
        d["item"] = it
    ab = _id(ability)
    if ab:
        d["ability"] = ab
    b = {}
    for k in _BOOST_KEYS:
        v = (boosts or {}).get(k)
        if v:
            b[k] = int(v)
    if b:
        d["boosts"] = b
    st = _id(status)
    if st in _STATUS:
        d["status"] = st
    s = {}
    for k in _STAT_KEYS:
        v = (stats or {}).get(k)
        if v:
            s[k] = int(round(float(v)))
    if s:
        d["stats"] = s
    if allies_fainted:
        d["allies_fainted"] = int(allies_fainted)
    return d


def forme_identity(base: Optional[dict], view: Optional[dict]) -> Optional[dict]:
    """``base`` (an ``identity``) AS the Mega forme ``view`` (``mega_preview.forme_view``): the forme's species and
    fixed ability, no held item (it holds its stone) and every stat moved by the forme's base-stat delta — the same
    estimate the Mega preview's own figures use."""
    if not base or not view or not view.get("forme"):
        return None
    d = dict(base)
    d["species"] = _id(view["forme"])
    d.pop("item", None)
    if view.get("ability"):
        d["ability"] = _id(view["ability"])
    if base.get("stats"):
        delta = view.get("delta") or {}
        d["stats"] = {k: max(1, int(round(v + float(delta.get(k) or 0.0)))) for k, v in base["stats"].items()}
    return d


def field(weather=None, terrain=None, gravity=False, wonder_room=False, reflect=False, light_screen=False,
          auras=None) -> dict:
    """The field for one band: the FIELD weather (the calculator applies Mega Sol itself), terrain, Gravity,
    Wonder Room, the DEFENDER side's screens (Aurora Veil = both) and the auras out. Items are already the active
    ones, so Magic Room is not passed again."""
    f = {}
    w, t = _id(weather), _id(terrain)
    if w:
        f["weather"] = w
    if t:
        f["terrain"] = t
    if gravity:
        f["gravity"] = True
    if wonder_room:
        f["wonder_room"] = True
    side = {}
    if reflect:
        side["reflect"] = True
    if light_screen:
        side["light_screen"] = True
    if side:
        f["def"] = side
    for a in auras or ():
        flag = _AURA_FLAGS.get(_id(a))
        if flag:
            f[flag] = True
    return f


def _hp(frac) -> float:
    return 1.0 if frac is None else max(0.0, min(1.0, float(frac)))


def band_query(att: Optional[dict], att_hp, move_id, dfn: Optional[dict], def_hp, fld: Optional[dict]) -> Optional[dict]:
    """The sidecar query for one band, with HP canonicalised so it caches: the defender at full HP unless the move
    reads the target's HP (then to the 1 %) or its ability only cares whether it is full (then full / 0.5); the
    attacker at full unless the move reads the user's HP or a pinch ability cares (then to the threshold)."""
    mv = _id(move_id)
    if not att or not dfn or not mv:
        return None
    a, d = dict(att), dict(dfn)
    ah, dh = _hp(att_hp), _hp(def_hp)
    if mv in _USER_HP_MOVES:
        aq = round(ah, 2)
    elif a.get("ability") in _PINCH_ABILITIES:
        thr = _PINCH_ABILITIES[a["ability"]]
        aq = round(thr * 0.9, 3) if 0.0 < ah <= thr else 1.0
    else:
        aq = 1.0
    if mv in _TARGET_HP_MOVES:
        dq = round(dh, 2)
    elif d.get("ability") in _FULL_HP_ABILITIES:
        dq = 1.0 if dh >= 1.0 else 0.5
    else:
        dq = 1.0
    if aq < 1.0:
        a["hp_frac"] = max(aq, 0.01)
    if dq < 1.0:
        d["hp_frac"] = max(dq, 0.01)
    q = {"a": a, "d": d, "move": mv}
    if fld:
        q["f"] = fld
    return q


def fraction(raw, def_hp) -> Tuple[float, float]:
    """(min, max) of a raw answer as fractions of the defender's REAL current HP (its max HP from the answer),
    clamped to [0, 1] — the ``_damage_band`` semantics."""
    lo, hi, _cur, max_hp = raw
    cur = max(1, int(round(max_hp * _hp(def_hp))))
    return min(1.0, max(0.0, lo / cur)), min(1.0, max(0.0, hi / cur))


class _Session:
    __slots__ = ("calc", "collect", "pending", "counts")

    def __init__(self, calc):
        self.calc = calc
        self.collect = True
        self.pending: dict = {}
        self.counts: "collections.Counter[str]" = collections.Counter()


def band(att, att_hp, move_id, dfn, def_hp, fld) -> Optional[Tuple[float, float]]:
    """The calculator's band for one (attacker, move, defender) inside an open session — or None: no session (the
    switch is off), no calculator here, a mon it cannot describe, or (pass 1) an answer not cached yet. None = the
    caller keeps its hand-written band."""
    s = getattr(_TLS, "session", None)
    if s is None:
        return None
    if def_hp is not None and float(def_hp) <= 0.0:
        return 0.0, 0.0                       # a fainted defender: (0, 0), as the hand-written band writes
    if s.calc is None:
        s.counts["band_unavailable"] += 1
        return None
    q = band_query(att, att_hp, move_id, dfn, def_hp, fld)
    if q is None:
        s.counts["band_no_identity"] += 1
        return None
    s.counts["bands"] += 1
    raw = s.calc.cached(q)
    if raw is not None:
        return fraction(raw, def_hp)
    if s.collect:
        s.pending.setdefault(_DC.query_key(q), q)
    else:
        s.counts["band_fallbacks"] += 1
    return None


def encode_with_calc(fn: Callable, *args, **kwargs):
    """Run an encoder entry point with the calculator behind its damage bands — the two passes of the module doc.
    A nested call (the live encoder's spliced offline encode) joins the open session. With no calculator in this
    process (no Node / package, ``VD_DAMAGE_CALC=0``, or it gave up after repeated failures) it encodes once with
    the hand-written bands and counts it."""
    if getattr(_TLS, "session", None) is not None:
        return fn(*args, **kwargs)
    calc = _DC.get_damage_calc()
    if calc is not None and calc.disabled:
        calc = None
    s = _Session(calc)
    _TLS.session = s
    try:
        out = fn(*args, **kwargs)
        if calc is None:
            COUNTS["encodes_unavailable"] += 1
        elif s.pending:
            calc.query(list(s.pending.values()))
            s.collect = False
            s.counts.clear()
            out = fn(*args, **kwargs)
            COUNTS["encodes_two_pass"] += 1
        else:
            COUNTS["encodes_one_pass"] += 1
        COUNTS.update(s.counts)
        return out
    finally:
        _TLS.session = None


def stats() -> dict:
    """The bridge's counters + the process calculator's (when one exists) — for run logs and the bot's status."""
    out = dict(COUNTS)
    calc = _DC._SINGLETON
    if calc is not None:
        out["calc"] = calc.stats()
    return out


# ── B5a: one stretch's counts (a generation's collection) for the run log ────────────────────────────────────
def snapshot() -> dict:
    """A copy of ``COUNTS``; ``since(snapshot())`` later = the counts of everything encoded in between."""
    return dict(COUNTS)


def since(before: dict) -> dict:
    """The counts added since ``before`` (a ``snapshot``), zeros dropped."""
    out = {}
    for k, v in COUNTS.items():
        d = int(v) - int(before.get(k, 0))
        if d:
            out[k] = d
    return out


def kept_share(counts: dict) -> float:
    """The share of asked bands that kept the hand-written value — no answer (``band_fallbacks``) or no calculator
    in the process (``band_unavailable``). A healthy calculator keeps this ~0; ``band_no_identity`` (a transformed
    mon) is by design and not counted."""
    kept = int(counts.get("band_fallbacks", 0)) + int(counts.get("band_unavailable", 0))
    asked = int(counts.get("bands", 0)) + int(counts.get("band_unavailable", 0))
    return kept / asked if asked else 0.0


def summary(counts: dict) -> str:
    """One run-log line for a stretch's counts ('' when nothing encoded with the switch on)."""
    enc = sum(int(counts.get(k, 0)) for k in ("encodes_one_pass", "encodes_two_pass", "encodes_unavailable"))
    if not enc:
        return ""
    return (f"damage calc: {enc} encodes (two-pass {int(counts.get('encodes_two_pass', 0))} · no calculator "
            f"{int(counts.get('encodes_unavailable', 0))}) · bands {int(counts.get('bands', 0))} · kept hand-written "
            f"{kept_share(counts):.2%} (fallbacks {int(counts.get('band_fallbacks', 0))} · no calculator "
            f"{int(counts.get('band_unavailable', 0))}) · no identity {int(counts.get('band_no_identity', 0))}")

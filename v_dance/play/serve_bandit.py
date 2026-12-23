"""Serve-side bandit — the ladder as the arbiter (era-5 design §3.0, 2026-09-01).

Every candidate we want to compare live (a battle checkpoint, a team-preview checkpoint, a serve
knob such as sampling temperature or the TP near-tie epsilon) is an ARM. Before each ladder game
the panel asks the bandit for an arm, the arm's models/knobs are applied to the served player, the
game is played, and the server's rating line (OLD → NEW for our account) is the reward: one
observation of per-game rating delta for that arm. Arms are interleaved PER GAME — every blocked
comparison this project ran was confounded by band equilibration, and 2a's regression took 50
games plus a manual rollback to catch; here a −15 pp arm dies at ~40 games automatically.

Allocation = Thompson sampling over each arm's mean per-game rating delta (Normal posterior with a
weak prior), after a short round-robin warm-up so no arm is judged on zero games. Retirement
(2026-09-03, USER "readjust the retire rule, except the adaptive arm") = the same quantity the
allocator optimises: after ``retire_min_games`` games an arm is retired when the posterior
probability that its mean per-game rating delta is below the incumbent's (by at least
``retire_margin_elo``) reaches ``retire_prob`` (default 0.90; Normal approximation on the observed
mean and sd, ``p_worse``). The old Wilson-upper-bound-on-win-rate rule was inert: at these win
rates it needed 30 % WR at 40 games or 40 % at 320 to fire, so nothing was ever retired. The
incumbent is never retired by the rule (only replaced by a human promotion) and neither is a
``learning`` arm — the adaptive τ arm whose games feed the nightly ladder PPO update
(``docs/w3b_ladder_ppo_design.md``): it bleeds rating by design and must keep playing.
Promotion is a HUMAN decision informed by the report (≥ 200 games per arm ≈ ±5 pp).

L2 learning share (2026-09-03, design §10): Thompson starves a losing learning arm (6 % of night 1), so
after the warm-up a coin with p = ``learning_share`` (config; 0.30) hands the game to the learning arm
instead of the Thompson draw — a FLOOR on its share of games (its rating cost is the accepted price of
the data). No learning arm / share 0 = pure Thompson (byte-identical allocation).

Byte-identical serve when disabled: ``VD_BANDIT=0`` (or no config file) → no arm is ever applied.
State persists in ``artifacts/bandit/<format>.json`` so a restart keeps the evidence.

Serve-mode PIN (2026-09-02, USER: "a toggle in Mission Control / a separate mode to ladder with a
frozen-weight version"): ``pinned`` names ONE arm that plays every game until unpinned — the frozen
mode (nothing ever trains live; the bandit only swaps FIXED checkpoints / serve knobs between games).
Set from the panel at runtime (takes effect at the next battle) or at launch via ``VD_BANDIT_PIN``
(an arm name; ``explore`` / ``0`` / ``none`` / ``off`` clears; unset keeps the persisted pin).
Pinned games still credit that arm's stats (they are real games of that arm) and carry ``pinned``
in the bench rows so a clean block can be read on its own (e.g. pin ``era5a_big6`` for 50 games).

Ladder LANES (2026-09-02, USER: "design for the 5-games-per-account limit so live sessions are
quicker"): several rated games run at once, each under the arm BOUND to its tag — every decision
swaps that arm's bundle in for its duration (``arm_scope``; the decision path is synchronous), the
warm-up counts games IN FLIGHT so five simultaneous searches still interleave the arms, and rewards
arrive per tag in any order.
"""
from __future__ import annotations

import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

_REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = _REPO / "config" / "serve_bandit.json"
STATE_DIR = _REPO / "artifacts" / "bandit"


# ── arms ─────────────────────────────────────────────────────────────────────
@dataclass
class Arm:
    name: str
    battle_ckpt: Optional[str] = None      # None / "default" = the deployed checkpoint
    tp_ckpt: Optional[str] = None          # None / "default" = the deployed TP checkpoint; "none" = NO team picker
                                           # (2026-10-03: the first-4 roster heuristic the self-play learner trains on)
    tau: float = 0.0                       # battle-policy sampling temperature (0 = argmax)
    top_p: float = 1.0
    tp_tie_eps: Optional[float] = None     # None = leave VD_TP_TIE_EPS as launched
    incumbent: bool = False
    note: str = ""
    # 2026-09-02 W3b decision 1: adapt-rules (serve-time logit tilt) PER ARM. None = the launch
    # default for argmax arms, but FORCED OFF for τ > 0 arms — the tilt is not recorded, so a
    # sampled decision under it could never be recomputed for PPO (docs/w3b_ladder_ppo_design.md §3).
    adapt_rules: Optional[bool] = None
    # 2026-09-03: the ADAPTIVE / learning arm (its games are the nightly ladder-PPO data): exempt
    # from the retire rule and labelled in both UIs. Exactly the τ arm that plays the incumbent.
    learning: bool = False
    # 2026-09-04 (USER "do this"): posterior WARM-START. A new chain head (KL ~0.01 from its predecessor) names the
    # arm it descends from; the bandit seeds ITS THOMPSON PRIOR with min(pred.n, warm_start_games) pseudo-games at the
    # predecessor's mean Δ/game (read from the state file — the predecessor is usually benched), instead of the wide
    # zero prior that made every fresh arm name soak up ~half the session's games. The arm's real record, P(worse)
    # and the retire rule never see the prior. Written by ladder_update.register_arm / register_twin_arm.
    prior_from: Optional[str] = None
    # 2026-09-04 B1 (USER: learning first): a FIXED share of the post-warm-up games for this arm (0.15 = 15 %).
    # Thompson maximises rating, which is no longer the objective; fixed shares make the ladder an experiment:
    # the learning head (its share = ``learning_share`` unless set here), the argmax twin (the instrument) and
    # era2 (the live control in the same band). Shares summing to 1 leave Thompson nothing; above 1 they are
    # scaled. Fixed-share arms are retire-EXEMPT (a human benches an instrument, the rule never does).
    share: Optional[float] = None

    def adapt_rules_for(self, launch_default: bool) -> bool:
        if self.adapt_rules is not None:
            return bool(self.adapt_rules)
        return bool(launch_default) and not (self.tau > 0.0)

    def uses_default(self, which: str) -> bool:
        v = self.battle_ckpt if which == "battle" else self.tp_ckpt
        return v is None or str(v).strip().lower() in ("", "default")

    def uses_no_tp(self) -> bool:
        """2026-10-03: ``tp_ckpt: \"none\"`` — the arm plays WITHOUT a team picker, i.e. the first-4 roster
        heuristic (``vgc_base._heuristic_team_order``). Both self-play collection paths build the learner without a
        picker, so this is the team preview every self-play checkpoint trained on (offline vs era2, g50 on
        Baltimore: 77.5 % first-4 vs 62.7 % with the served picker)."""
        return str(self.tp_ckpt or "").strip().lower() == "none"


@dataclass
class ArmStats:
    n: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    sum_delta: float = 0.0
    sumsq_delta: float = 0.0
    retired: bool = False
    retired_reason: str = ""
    last_played: float = 0.0

    def mean_delta(self) -> float:
        return self.sum_delta / self.n if self.n else 0.0

    def win_rate(self) -> Optional[float]:
        d = self.wins + self.losses
        return (self.wins / d) if d else None


def load_arms(path: Path, *, exists=None) -> List[Arm]:
    """Read the arms config. Arms whose checkpoint file is missing are DROPPED with a note (a
    typo'd path must not silently become 'default'). ``exists`` is injectable for tests."""
    exists = exists or (lambda p: Path(p).is_file())
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    arms: List[Arm] = []
    for raw in cfg.get("arms") or []:
        a = Arm(name=str(raw["name"]), battle_ckpt=raw.get("battle_ckpt"), tp_ckpt=raw.get("tp_ckpt"),
                tau=float(raw.get("tau", 0.0) or 0.0), top_p=float(raw.get("top_p", 1.0) or 1.0),
                tp_tie_eps=(None if raw.get("tp_tie_eps") is None else float(raw["tp_tie_eps"])),
                incumbent=bool(raw.get("incumbent", False)), note=str(raw.get("note", "")),
                adapt_rules=(None if raw.get("adapt_rules") is None else bool(raw["adapt_rules"])),
                learning=bool(raw.get("learning", False)),
                prior_from=(str(raw["prior_from"]) if raw.get("prior_from") else None),
                share=(None if raw.get("share") is None else float(raw["share"])))
        missing = [w for w, v in (("battle", a.battle_ckpt), ("tp", a.tp_ckpt))
                   if not a.uses_default(w) and not (w == "tp" and a.uses_no_tp()) and not exists(_resolve(v))]
        if missing:
            print(f"[bandit] arm {a.name!r} DROPPED — missing {missing} checkpoint file(s)")
            continue
        if raw.get("matchup_rules"):                  # the hand-written matchup rules were removed 2026-10-04
            print(f"[bandit] arm {a.name!r}: 'matchup_rules' {list(raw['matchup_rules'])} IGNORED — the rule code "
                  f"was removed (2026-10-04); the arm plays without it")
        arms.append(a)
    if arms and not any(a.incumbent for a in arms):
        arms[0].incumbent = True
    return arms


def config_params(path: Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    # 2026-09-03: ``retire_margin`` (the old Wilson win-rate rule) is ignored if still present.
    return {k: cfg[k] for k in ("prior_games", "prior_sd", "min_games", "retire_min_games",
                                "retire_prob", "retire_margin_elo", "learning_share",
                                "warm_start_games") if k in cfg}


def _resolve(p) -> Path:
    p = Path(str(p))
    return p if p.is_absolute() else (_REPO / p)


# ── applying an arm to the served player ─────────────────────────────────────
def load_bundle(arm: Arm, cache: dict, *, default_battle, default_tp, device: str = "cpu",
                seed: int = 0, loader=None, adapt_rules_default: bool = False) -> dict:
    """Everything an arm needs at decision time — the battle net + heads, the team chooser (+ vocab
    / cfg) and the serve knobs — loaded ONCE per checkpoint path (``cache``). 2026-09-02 (lanes):
    bundles are also resolved PER BATTLE TAG while several games run at once, so a bundle is
    self-contained (its own sampling RNG included). ``loader`` is injectable: ``(kind, path) ->
    loaded tuple`` (tests)."""
    import numpy as np
    if loader is None:
        from v_dance.play import model_io as _M

        def loader(kind, path):
            return (_M.load_bc_policy(path, device) if kind == "battle"
                    else _M.load_team_chooser(path, device))
    bpath = Path(default_battle) if arm.uses_default("battle") else _resolve(arm.battle_ckpt)
    bkey = ("battle", str(bpath))
    if bkey not in cache:
        cache[bkey] = loader("battle", bpath)
        # 2026-10-05 B5a: launch echo — the arm's net plays with the damage numbers it was trained on (the model's
        # stamp drives the player's encoder per decision; no arm-level override exists)
        _calc = getattr(cache[bkey][0], "_damage_calc", False) is True
        print(f"[bandit] arm {arm.name!r}: {bpath.parent.name}/{bpath.name} — damage numbers: "
              f"{'the official CALCULATOR' if _calc else 'hand-written'}")
    model, heads = cache[bkey]
    if arm.uses_no_tp():                              # 2026-10-03: no picker → the first-4 heuristic
        chooser, vocab, cfg = None, None, None
    else:
        tpath = Path(default_tp) if arm.uses_default("tp") else _resolve(arm.tp_ckpt)
        tkey = ("tp", str(tpath))
        if tkey not in cache:
            cache[tkey] = loader("tp", tpath)
        chooser, vocab, cfg = cache[tkey]
    return {"name": arm.name, "model": model, "heads": heads, "chooser": chooser, "vocab": vocab,
            "cfg": cfg, "tau": float(arm.tau), "top_p": float(arm.top_p),
            "tp_tie_eps": arm.tp_tie_eps,
            "adapt_rules": arm.adapt_rules_for(adapt_rules_default),
            "rng": (np.random.default_rng(seed) if arm.tau > 0.0 else None)}


_PLAYER_FIELDS = ("_model", "_model_heads", "_team_chooser", "_tc_vocab", "_tc_cfg",
                  "_temperature", "_top_p", "_rng", "_arm_name", "_adapt_rules")


def _bundle_values(b: dict) -> tuple:
    return (b["model"], b["heads"], b["chooser"], b["vocab"], b["cfg"], b["tau"], b["top_p"],
            b["rng"], b["name"], bool(b.get("adapt_rules", False)))


def apply_bundle(player, bundle: dict) -> None:
    """Make ``bundle`` the player's DEFAULT serve stack (what a game without a per-tag resolution
    plays, and what the player reports as its current arm)."""
    for k, v in zip(_PLAYER_FIELDS, _bundle_values(bundle)):
        setattr(player, k, v)
    if bundle["tp_tie_eps"] is not None:              # model_io reads it per decision
        os.environ["VD_TP_TIE_EPS"] = str(bundle["tp_tie_eps"])


def apply_arm(host, arm: Arm, cache: dict, *, default_battle, default_tp, device: str = "cpu",
              seed: int = 0, loader=None, adapt_rules_default: Optional[bool] = None) -> None:
    """Swap the served ``VGCPlayer``'s model handles + serve knobs to ``arm`` — the one-lane path,
    and the DEFAULT stack under lanes (live games resolve their own arm via ``arm_scope``).
    Models load ONCE per checkpoint path (``cache``). ``adapt_rules_default`` None = keep the
    player's current flag as the launch default."""
    if adapt_rules_default is None:
        adapt_rules_default = bool(getattr(host.player, "_adapt_rules", False))
    apply_bundle(host.player, load_bundle(arm, cache, default_battle=default_battle,
                                         default_tp=default_tp, device=device, seed=seed,
                                         loader=loader, adapt_rules_default=adapt_rules_default))


@contextmanager
def arm_scope(player, tag: str):
    """2026-09-02 (lanes): decide THIS battle under the arm bound to its tag. The online harness
    installs ``player._arm_resolver`` (``tag -> bundle | None``) when the bandit is on; with
    several games open at once the player's default stack may belong to another game, so each
    decision swaps the bound bundle in for its duration and restores afterwards (the decision
    path is synchronous — nothing interleaves inside the scope). No resolver / no bundle → no-op,
    byte-identical to the one-lane serve."""
    resolver = getattr(player, "_arm_resolver", None)
    bundle = None
    if resolver is not None:
        try:
            bundle = resolver(tag)
        except Exception:
            bundle = None
    if not bundle:
        yield None
        return
    saved = tuple(getattr(player, k, None) for k in _PLAYER_FIELDS)
    saved_eps = os.environ.get("VD_TP_TIE_EPS")
    apply_bundle(player, bundle)
    try:
        yield bundle
    finally:
        for k, v in zip(_PLAYER_FIELDS, saved):
            setattr(player, k, v)
        if bundle["tp_tie_eps"] is not None:
            if saved_eps is None:
                os.environ.pop("VD_TP_TIE_EPS", None)
            else:
                os.environ["VD_TP_TIE_EPS"] = saved_eps


# ── the bandit ───────────────────────────────────────────────────────────────
class ServeBandit:
    def __init__(self, arms: List[Arm], *, fmt: str, state_path: Optional[Path] = None,
                 applier: Optional[Callable[[Arm], None]] = None, seed: int = 0,
                 prior_games: float = 5.0, prior_sd: float = 25.0, min_games: int = 8,
                 retire_min_games: int = 40, retire_prob: float = 0.90,
                 retire_margin_elo: float = 0.0, learning_share: float = 0.0, now=None,
                 warm_start_games: float = 50.0):
        import numpy as np
        if not arms:
            raise ValueError("ServeBandit needs at least one arm")
        self.arms = list(arms)
        self.by_name = {a.name: a for a in self.arms}
        if len(self.by_name) != len(self.arms):
            raise ValueError("duplicate arm names")
        self.fmt = fmt
        self.state_path = Path(state_path) if state_path else (STATE_DIR / f"{fmt}.json")
        self.applier = applier
        self.rng = np.random.default_rng(seed)
        self.prior_games = float(prior_games)
        self.prior_sd = float(prior_sd)
        self.min_games = int(min_games)
        self.retire_min_games = int(retire_min_games)
        self.retire_prob = float(retire_prob)                 # 2026-09-03: P(worse than the incumbent)
        self.retire_margin_elo = float(retire_margin_elo)     # ... by at least this many Elo per game
        self.learning_share = float(learning_share)           # 2026-09-03 L2: the learning arm's floor share
        # 2026-09-04: cap on the pseudo-games a new arm inherits from its ``prior_from`` predecessor (0 = off)
        self.warm_start_games = float(warm_start_games)
        self.warm: Dict[str, tuple] = {}            # arm name -> (pseudo_n, pseudo_sum_delta), Thompson only
        # 2026-09-04: records of arms NOT in the current roster (benched frozen arms, rotated chain heads, retired
        # twins) — kept verbatim and written back by save(). Before this, the first save after a roster change
        # DROPPED them: ppo_20260904c lost its 13:51 session, and a warm-start predecessor vanished one restart later.
        self.extra_stats: Dict[str, dict] = {}
        self._now = now or time.time
        self.stats: Dict[str, ArmStats] = {a.name: ArmStats() for a in self.arms}
        self.pending: Optional[str] = None          # arm applied for the NEXT battle
        self.by_tag: Dict[str, str] = {}            # base tag -> arm name
        self.current: Optional[str] = None          # arm currently applied to the player
        self.pinned: Optional[str] = None           # serve-mode pin: this arm plays EVERY game (frozen)
        # 2026-09-02 (lanes): games bound but not yet rewarded, per arm — the warm-up counts them so
        # five simultaneous searches still rotate the arms; the tags that were pinned when bound.
        self.in_flight: Dict[str, int] = {a.name: 0 for a in self.arms}
        self.pinned_tags: List[str] = []
        self.load()

    # -- persistence --
    def load(self) -> None:
        try:
            d = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        raw_stats = d.get("stats") or {}
        for name, s in raw_stats.items():
            if name in self.stats:
                self.stats[name] = ArmStats(**{k: s.get(k, getattr(ArmStats(), k))
                                               for k in ArmStats.__dataclass_fields__})
        self.extra_stats = {name: s for name, s in raw_stats.items()
                            if name not in self.stats and isinstance(s, dict)}
        # 2026-09-04 posterior warm-start: the predecessor's record (usually a BENCHED arm — present in the state
        # file, absent from self.arms) LENDS min(n, warm_start_games) pseudo-games at its mean, for Thompson only.
        # 2026-09-05 (USER: "the 🔥 prior 50 g tag hasn't disappeared at 100 games"): the lent pseudo-games are a
        # STAND-IN for the games the arm has not played yet, not extra evidence — each real game displaces one
        # (``warm_prior``), so the prior is gone at warm_start_games real games. ``self.warm`` = the lent amount
        # (cap, cap × predecessor mean); what is LEFT comes from ``warm_prior(name)``.
        self.warm = {}
        if self.warm_start_games > 0.0:
            for a in self.arms:
                src = getattr(a, "prior_from", None)
                ps = raw_stats.get(src) if src else None
                n = int((ps or {}).get("n") or 0)
                if n <= 0:
                    continue
                w_n = float(min(n, self.warm_start_games))
                self.warm[a.name] = (w_n, w_n * float(ps.get("sum_delta") or 0.0) / n)
        self.by_tag = dict(list((d.get("by_tag") or {}).items())[-200:])
        pin = d.get("pinned")                       # 2026-09-02: the frozen mode survives a restart
        self.pinned = pin if (isinstance(pin, str) and pin in self.by_name) else None
        self.pinned_tags = [t for t in (d.get("pinned_tags") or []) if isinstance(t, str)][-200:]

    def save(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"fmt": self.fmt, "saved": self._now(),
                                       # off-roster records first, the live roster's on top (2026-09-04)
                                       "stats": {**self.extra_stats, **{k: asdict(v) for k, v in self.stats.items()}},
                                       "by_tag": dict(list(self.by_tag.items())[-200:]),
                                       "pinned": self.pinned,
                                       "pinned_tags": self.pinned_tags[-200:]},
                                      indent=1), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except Exception:
            pass                                    # persistence must never break play

    # -- queries --
    @property
    def incumbent(self) -> Arm:
        return next((a for a in self.arms if a.incumbent), self.arms[0])

    def active_arms(self) -> List[Arm]:
        return [a for a in self.arms if not self.stats[a.name].retired]

    @staticmethod
    def base_tag(tag: str) -> str:
        parts = (tag or "").lstrip(">").split("-")
        return "-".join(parts[:3]) if len(parts) >= 3 else (tag or "")

    # -- allocation --
    def choose(self) -> Arm:
        """The arm for the NEXT battle. Idempotent while that battle has not started (a second
        call before ``bind`` returns the same arm — the search and challenge paths both ask)."""
        if self.pinned and self.pinned in self.by_name:   # FROZEN mode: the pin beats everything,
            self.pending = self.pinned                     # a retired flag included (human choice)
            return self.by_name[self.pinned]
        if self.pending and self.pending in self.by_name and not self.stats[self.pending].retired:
            return self.by_name[self.pending]
        active = self.active_arms() or [self.incumbent]

        def played(a):                              # rewarded + in flight (lanes, 2026-09-02)
            return self.stats[a.name].n + self.in_flight.get(a.name, 0)
        under = [a for a in active if played(a) < self.min_games]
        if under:                                   # warm-up: fewest games first, config order
            arm = min(under, key=lambda a: (played(a), self.arms.index(a)))
        elif (fixed := self._floor_turn(active, played)) is not None:   # L2 floor + 2026-09-04 fixed shares
            arm = fixed
        else:                                       # Thompson over mean per-game rating delta
            best, best_s = None, -math.inf
            for a in active:
                s = self.stats[a.name]
                w_n, w_sum = self.warm_prior(a.name)               # 2026-09-04/05: pseudo-games still lent
                n_eff = self.prior_games + s.n + w_n
                mean = (s.sum_delta + w_sum) / n_eff
                sd = self.prior_sd / math.sqrt(n_eff)
                sample = float(self.rng.normal(mean, sd))
                if sample > best_s:
                    best, best_s = a, sample
            arm = best or self.incumbent
        self.pending = arm.name
        return arm

    def _floor_groups(self, active) -> list:
        """2026-09-04 B1: the fixed-share allocation as ``[(arms, share)]``. Every active arm with an explicit
        ``share`` is its own group; the learning arms WITHOUT one share ``learning_share`` as a group (the
        2026-09-03 L2 floor). Shares summing above 1 are scaled down proportionally; whatever is left below 1
        is Thompson's."""
        groups = [([a], float(a.share)) for a in active if a.share is not None and a.share > 0.0]
        learn = [a for a in active if a.learning and a.share is None]
        if learn and self.learning_share > 0.0:
            groups.append((learn, float(self.learning_share)))
        total = sum(s for _, s in groups)
        if total > 1.0:
            groups = [(g, s / total) for g, s in groups]
        return groups

    def _floor_turn(self, active, played):
        """The arm that takes the next game by its fixed share, or None → Thompson. With no floors at all the
        RNG is NOT consumed (the Thompson sequence is unchanged — the pre-L2 contract). Inside a group the
        arm with the fewest games goes first."""
        groups = self._floor_groups(active)
        if not groups:
            return None
        u = float(self.rng.random())
        acc = 0.0
        for arms, share in groups:
            acc += share
            if u < acc:
                return min(arms, key=lambda a: (played(a), self.arms.index(a)))
        return None

    def apply_pending(self) -> Optional[Arm]:
        """Apply the pending arm to the served player (via ``applier``); no-op without one."""
        arm = self.choose()
        if self.applier is not None and self.current != arm.name:
            self.applier(arm)
        self.current = arm.name
        return arm

    def pin(self, name: Optional[str]) -> Optional[str]:
        """Serve-mode pin (2026-09-02). ``name`` = an arm → that arm plays every game from the NEXT
        battle on (frozen mode); ``None`` / "" → unpin (Thompson explores again). Unknown names
        raise — a typo must never silently become 'explore'. A change drops the pending choice so
        the next ``apply_pending`` re-picks; persisted with the state."""
        name = (name or "").strip() or None
        if name is not None and name not in self.by_name:
            raise ValueError(f"unknown arm {name!r} — arms: {', '.join(self.by_name)}")
        if name == self.pinned:
            return self.pinned
        self.pinned = name
        self.pending = None
        self.save()
        return self.pinned

    def bind(self, tag: str) -> Optional[str]:
        """A battle started: attribute it to the pending arm (else to the current one)."""
        name = self.pending or self.current
        if not name:
            return None
        base = self.base_tag(tag)
        if base not in self.by_tag:
            self.by_tag[base] = name
            if len(self.by_tag) > 512:
                for k in list(self.by_tag)[:-256]:
                    self.by_tag.pop(k, None)
            self.in_flight[name] = self.in_flight.get(name, 0) + 1
            if self.pinned == name:                 # remember: this game was a frozen-mode game
                self.pinned_tags.append(base)
                del self.pinned_tags[:-200]
            self.save()                             # by_tag + pinned_tags survive a restart mid-game
        self.pending = None
        return self.by_tag[base]

    def arm_for(self, tag: str) -> Optional[str]:
        return self.by_tag.get(self.base_tag(tag))

    def pinned_for(self, tag: str) -> bool:
        """Was this battle bound while its arm was pinned (a frozen-mode game)?"""
        return self.base_tag(tag) in self.pinned_tags

    # -- reward --
    def observe(self, tag: str, delta: float, won: Optional[bool] = None) -> Optional[str]:
        """Our post-game rating change for ``tag`` → one observation for its arm."""
        name = self.arm_for(tag)
        if name is None or name not in self.stats:
            return None
        s = self.stats[name]
        s.n += 1
        self.in_flight[name] = max(0, self.in_flight.get(name, 0) - 1)
        s.sum_delta += float(delta)
        s.sumsq_delta += float(delta) ** 2
        if won is None:
            won = (delta > 0) if delta != 0 else None
        if won is True:
            s.wins += 1
        elif won is False:
            s.losses += 1
        else:
            s.draws += 1
        s.last_played = self._now()
        self._maybe_retire()
        self.save()
        return name

    def _delta_posterior(self, name: str):
        """``(mean, standard error)`` of the arm's per-game rating delta — a Normal approximation on
        the observed mean with the observed sd (``prior_sd`` when fewer than 2 games / no spread)."""
        s = self.stats[name]
        if s.n <= 0:
            return 0.0, self.prior_sd
        mean = s.sum_delta / s.n
        var = max(s.sumsq_delta / s.n - mean * mean, 0.0)
        sd = math.sqrt(var) if (s.n >= 2 and var > 0.0) else self.prior_sd
        return mean, sd / math.sqrt(s.n)

    def p_worse(self, name: str) -> Optional[float]:
        """2026-09-03: the retire rule's number — P(arm's mean Δ/game < incumbent's − ``retire_margin_elo``)
        under the two Normal posteriors (one-sided). None for the incumbent itself or before either
        side has a game. Shown per arm in both UIs."""
        if name == self.incumbent.name or name not in self.stats:
            return None
        s, inc = self.stats[name], self.stats[self.incumbent.name]
        if s.n <= 0 or inc.n <= 0:
            return None
        m, se = self._delta_posterior(name)
        im, ise = self._delta_posterior(self.incumbent.name)
        z = (im - m - self.retire_margin_elo) / math.sqrt(se * se + ise * ise)
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    def _maybe_retire(self) -> None:
        """2026-09-03 rule: after ``retire_min_games`` games (both the arm and the incumbent), retire an
        arm when ``p_worse`` ≥ ``retire_prob``. Never the incumbent, never a ``learning`` arm."""
        inc = self.stats[self.incumbent.name]
        if inc.n < self.retire_min_games:
            return                                  # nothing to compare against yet
        for a in self.arms:
            s = self.stats[a.name]
            # 2026-09-04 B1: a fixed-share arm is an instrument (the twin) or the control (era2) — exempt too
            if a.incumbent or a.learning or a.share is not None or s.retired:
                continue
            if s.n < self.retire_min_games:
                continue
            p = self.p_worse(a.name)
            if p is not None and p >= self.retire_prob:
                s.retired = True
                s.retired_reason = (f"P(worse than incumbent {self.incumbent.name}) = {p:.2f} ≥ "
                                    f"{self.retire_prob:.2f} after {s.n} games "
                                    f"({s.mean_delta():+.1f}/g vs {inc.mean_delta():+.1f}/g)")

    def warm_prior(self, name: str) -> tuple:
        """2026-09-05: the pseudo-games STILL in ``name``'s Thompson prior as ``(w_n, w_sum)`` — the lent amount
        (``self.warm``) minus one per real game the arm has played, never negative. The predecessor's record stands
        in for games not yet played; once the arm has ``warm_start_games`` games of its own the prior is gone."""
        cap, cap_sum = self.warm.get(name, (0.0, 0.0))
        if cap <= 0.0:
            return 0.0, 0.0
        left = max(0.0, cap - float(self.stats[name].n if name in self.stats else 0))
        return left, cap_sum * left / cap

    def thompson_share(self) -> float:
        """2026-09-05: the fraction of the post-warm-up games Thompson allocates (1 − the fixed / floor shares of the
        active arms). 0 = the fixed shares take every game and the sampler, warm-start priors included, is idle."""
        return max(0.0, 1.0 - sum(s for _, s in self._floor_groups(self.active_arms())))

    def rule(self) -> dict:
        """The allocation / retire parameters + the learning arms, for the UIs' arms panel."""
        return {"min_games": self.min_games, "retire_min_games": self.retire_min_games,
                "retire_prob": self.retire_prob, "retire_margin_elo": self.retire_margin_elo,
                "incumbent": self.incumbent.name,
                "learning": [a.name for a in self.arms if a.learning],
                "learning_share": self.learning_share,
                "warm_start_games": self.warm_start_games,
                # 2026-09-04 B1: the fixed shares (name -> fraction), for the UIs
                "shares": {a.name: a.share for a in self.arms if a.share is not None},
                # 2026-09-05: what is left for the sampler (0 = idle: fixed shares sum to 1)
                "thompson_share": round(self.thompson_share(), 3)}

    # -- reporting --
    def summary(self) -> List[dict]:
        out = []
        for a in self.arms:
            s = self.stats[a.name]
            wr = s.win_rate()
            out.append({"name": a.name, "incumbent": a.incumbent, "n": s.n, "wins": s.wins,
                        "losses": s.losses, "draws": s.draws,
                        "mean_delta": round(s.mean_delta(), 1), "win_rate": (None if wr is None else round(wr, 3)),
                        "retired": s.retired, "reason": s.retired_reason,
                        "pending": (self.pending == a.name), "current": (self.current == a.name),
                        "pinned": (self.pinned == a.name),
                        "in_flight": self.in_flight.get(a.name, 0),
                        # 2026-09-03: the learning label + the retire rule's number per arm
                        "learning": a.learning,
                        "p_worse": (None if (p := self.p_worse(a.name)) is None else round(p, 3)),
                        # 2026-09-04: the inherited Thompson prior (pseudo-games), never part of the record above;
                        # 2026-09-05: ``warm_games`` = what is LEFT (one leaves per real game; 0 hides the badge),
                        # ``warm_cap`` = what was lent at registration
                        "prior_from": a.prior_from,
                        "warm_games": int(round(self.warm_prior(a.name)[0])),
                        "warm_cap": int(round(self.warm.get(a.name, (0.0, 0.0))[0])),
                        "share": a.share,
                        "tau": a.tau, "tp_tie_eps": a.tp_tie_eps, "note": a.note})
        return out

    def banner(self) -> str:
        active = [a.name for a in self.active_arms()]
        pin = f"; PINNED → {self.pinned} (frozen: every game until unpinned)" if self.pinned else ""
        learn = [a.name for a in self.arms if a.learning]
        exempt = (f" (learning arm(s) exempt: {', '.join(learn)}"
                  + (f", floor share {self.learning_share:.0%}" if self.learning_share > 0 else "") + ")") if learn else ""
        fixed = [a for a in self.arms if a.share is not None]
        shares = ("; fixed shares: " + ", ".join(f"{a.name} {a.share:.0%}" for a in fixed)
                  + " (retire-exempt)") if fixed else ""
        # 2026-09-05: the sampler's own share (0 % = fixed shares take every game, priors idle) + what is LEFT of each prior
        groups = self._floor_groups(self.active_arms())
        thompson = (f"; Thompson's share {self.thompson_share():.0%}"
                    + (" (fixed shares take every game: the sampler and its priors are idle)"
                       if self.thompson_share() <= 1e-9 else "")) if groups else ""
        warm = ("; prior warm-start (a real game displaces a pseudo-game): " + ", ".join(
            f"{n} ({self.warm_prior(n)[0]:.0f}/{w_n:.0f} g left @ {w_sum / w_n:+.1f}/g from {self.by_name[n].prior_from})"
            for n, (w_n, w_sum) in self.warm.items() if w_n > 0)) if self.warm else ""
        return (f"[online] serve BANDIT ACTIVE — {len(active)} arm(s), incumbent {self.incumbent.name}: "
                f"{', '.join(active)}; warm-up {self.min_games} g/arm, retire at ≥{self.retire_min_games} g "
                f"if P(worse than the incumbent) ≥ {self.retire_prob:.2f}{exempt}{shares}{thompson}{warm}; "
                f"state {self.state_path.name}{pin}")


# ── launch-time pin from the environment (VD_BANDIT_PIN) ─────────────────────
_ENV_PIN_CLEAR = {"0", "none", "off", "explore", "bandit", "unpin"}


def apply_env_pin(bandit: "ServeBandit", raw: Optional[str]) -> str:
    """``VD_BANDIT_PIN`` at launch: unset/blank → keep whatever the state file holds; ``explore`` /
    ``0`` / ``none`` / ``off`` → clear the pin; an arm name → pin it. An unknown name is refused
    LOUDLY and the persisted pin stays (a typo must not silently become 'explore'). Returns a
    one-line note for the launch log ('' = nothing to say)."""
    raw = (raw or "").strip()
    if not raw:
        return (f"[bandit] pin restored from state: {bandit.pinned} (frozen — every game)"
                if bandit.pinned else "")
    if raw.lower() in _ENV_PIN_CLEAR:
        had = bandit.pinned
        bandit.pin(None)
        return f"[bandit] VD_BANDIT_PIN={raw}: pin cleared (was {had}) — exploring" if had else ""
    try:
        bandit.pin(raw)
    except ValueError as exc:
        return f"[bandit] VD_BANDIT_PIN={raw!r} IGNORED — {exc}"
    return f"[bandit] VD_BANDIT_PIN={raw}: PINNED (frozen — every game until unpinned)"


# ── the site's official numbers (the true "elo reflector") ───────────────────
SITE_USER_AGENT = "Mozilla/5.0 (compatible; Victory-Dance/1.0; VGC ladder bot; profile-rating poll)"


def fetch_official_ratings(userid: str, timeout: float = 6.0, opener=None) -> dict:
    """``https://pokemonshowdown.com/users/<userid>.json`` → {format_id: {elo, gxe, glicko,
    glicko_dev, w, l}}. The site's own numbers (Elo shown on the profile, GXE, Glicko-1 with its
    deviation, lifetime W/L per format). ``opener`` injectable for tests."""
    import urllib.request
    url = f"https://pokemonshowdown.com/users/{userid}.json"
    if opener is None:
        def opener(u):
            # 2026-09-02 live check: the site answers 403 to the default "Python-urllib/x.y"
            # User-Agent (Cloudflare bot rule) and 200 to anything else — send our own.
            req = urllib.request.Request(u, headers={"User-Agent": SITE_USER_AGENT,
                                                     "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:    # noqa: S310 (fixed host)
                return r.read().decode("utf-8")
    d = json.loads(opener(url))
    out = {}
    for fmt, r in (d.get("ratings") or {}).items():
        try:
            out[fmt] = {"elo": int(round(float(r.get("elo") or 0))),
                        "gxe": (None if r.get("gxe") is None else float(r["gxe"])),
                        "glicko": (None if r.get("rpr") is None else int(round(float(r["rpr"])))),
                        "glicko_dev": (None if r.get("rprd") is None else int(round(float(r["rprd"])))),
                        "w": int(r.get("w") or 0), "l": int(r.get("l") or 0)}
        except (TypeError, ValueError):
            continue
    return out

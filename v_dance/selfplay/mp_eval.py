"""Multiprocessing EVAL — the gauntlet across worker processes (task #19, Fix A).

Once collection is multiprocessed (#14), the per-gen gauntlet (scripted ladder + the 360-game
prev_best mirror, ~540 games) becomes the bottleneck — it's the same GIL-bound asyncio shape the
old collection had. This module fans the gauntlet's independent (opponent × team-pairing) battles
across the SAME persistent worker pool, so eval gets the same ~2x.

It's SIMPLER than collection: the candidate is already a checkpoint FILE on disk (``gen{N}.pt``,
saved before eval) and ``prev_best`` is the champion's path, so there's NO weight handoff; workers
just play their slice and TALLY ``(wins, finished)`` per opponent — no critic, no trajectories, no
league/PFSP. Mirrors ``gauntlet.run_gauntlet``'s per-descriptor logic exactly so the result is the
same ``{kind: (wins, finished)}``.

The plan (``build_eval_specs``) and the dispatch (``_eval_specs`` with an injected player factory)
are offline-tested; only ``eval_worker`` / ``_build_eval_players_real`` touch poke-env. Top level
stays torch-/poke-env-free."""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from v_dance.play.parallel_battles import (close_players, discount_forfeits, eval_account_names,
                                           gen_salt, play_pairing, run_jobs)
from v_dance.selfplay.mp_collect import partition_specs   # round-robin split (generic over any list)

log = logging.getLogger(__name__)


@dataclass
class EvalSpec:
    """One gauntlet chunk: ``n`` battles of the candidate vs ``kind`` on the ``team_a`` vs
    ``team_b`` pairing. ``uid`` is globally unique within the gen so worker account names never
    collide across processes; ``gen`` (22d) folds the GENERATION into those names so they don't
    collide across gens either (a stale challenge from one gen vs the next gen's reuse)."""
    kind: str
    team_a: str
    team_b: str
    n: int
    uid: int
    gen: int = 0
    opp_ckpt: Optional[str] = None     # PANEL (2026-10-01): a fixed checkpoint opponent; kind = "panel:<name>"
    cand_tp: Optional[str] = None      # 2026-10-03: the CANDIDATE's own team picker (its co-trained pair); None = the shared one


# ── the PANEL (2026-10-01) ─────────────────────────────────────────────────────
# Every generation also plays a FIXED set of checkpoints (era2 + held-out clones) on RANDOM teams for
# both sides — the yardstick self-play never had: its own gate (own-team mirror vs its previous best +
# saturated scripted bots) rose all run while the champion stayed at 50 % vs era2. Panel games ride in
# the SAME parallel batch as the gauntlet (one fan-out across the worker processes).
from v_dance.selfplay.gate import HELDOUT_PREFIX, PANEL_PREFIX   # noqa: E402  ("panel:" / "heldout:"; gate.py is pure)


def build_panel_specs(panel: dict, team_pool, battles_per_opponent: int, *, matchup_seed: int = 0,
                      gen: int = 0, uid_start: int = 0, games_per_pairing: int = 4,
                      own_team=None, pins: Optional[dict] = None, prefix: str = PANEL_PREFIX) -> List[EvalSpec]:
    """``battles_per_opponent`` games vs EACH ``panel`` checkpoint (``{name: path}``), on random team
    pairings (the same pairings for every opponent, so they are comparable), ``games_per_pairing``
    games per pairing (each chunk builds two players that each load a checkpoint — 4 per pairing
    cuts those loads 4x). ``own_team`` (the ladder shape): the candidate ALWAYS plays that team, the
    opponent a random pool team (no mirrors). ``pins`` (2026-10-05 B5b) ``{name: team}``: that opponent ALWAYS plays
    its pinned team (a frozen net on the team it was trained on — d39 / g18 on the served team) against the same
    candidate side. ``prefix`` = the result-key group (``panel:`` / ``heldout:``)."""
    from v_dance.eval.gauntlet import canonical_own_team, own_team_matchups, team_matchups
    k = max(1, int(games_per_pairing))
    n_pairs = max(1, int(battles_per_opponent) // k)
    if own_team:
        own = canonical_own_team(own_team, team_pool)
        pairs = own_team_matchups(own, [t for t in team_pool if t != own], n_pairs, mirror_frac=0.0,
                                  weights=None, seed=matchup_seed)
    else:
        pairs = team_matchups(team_pool, n_pairs, seed=matchup_seed)
    specs: List[EvalSpec] = []
    uid = int(uid_start)
    for name, ckpt in panel.items():
        pin = (pins or {}).get(name)
        for team_a, team_b, n in pairs:
            uid += 1
            specs.append(EvalSpec(prefix + str(name), team_a, pin or team_b, n * k, uid, gen,
                                  opp_ckpt=str(ckpt)))
    return specs


def build_eval_specs(opponents, team_pool, battles_per_opponent: int, *, matchup_seed: int = 0,
                     mirror_battles: Optional[int] = None, gen: int = 0,
                     own_team=None, n_ways: int = 1) -> List[EvalSpec]:
    """Plan the gauntlet as flat picklable specs — the same descriptor set ``run_gauntlet`` builds
    (the prev_best mirror gets ``mirror_battles`` instead of the scripted count). ``gen`` (22d) is
    stamped onto every spec so the worker account names fold in the generation. Torch-free.
    ``own_team`` (W2): the own seat every chunk - ``gauntlet.eval_pairings``; the own-vs-own
    mirror is then ONE pairing, so it is subdivided ``n_ways`` (else a 360-game mirror would
    run in a single worker while the rest idle)."""
    from v_dance.eval.gauntlet import eval_pairings, subdivide_pairings
    specs: List[EvalSpec] = []
    uid = 0
    for kind in opponents:
        nb = mirror_battles if (kind == "prev_best" and mirror_battles) else battles_per_opponent
        pairs = eval_pairings(kind, team_pool, nb, seed=matchup_seed, own_team=own_team)
        if own_team and n_ways > 1:
            pairs = subdivide_pairings(pairs, int(n_ways))
        for team_a, team_b, n in pairs:
            uid += 1
            specs.append(EvalSpec(kind, team_a, team_b, n, uid, gen))
    return specs


def merge_eval_results(results):
    """Fold per-worker ``{"acc": {kind:(w,f)}, "source": {...}}`` dicts into
    ``({kind: (wins, finished)}, source_counts)``. ``None`` (a dead worker) is skipped."""
    acc: dict = {}
    source: Counter = Counter()
    for r in results:
        if r is None:
            continue
        for k, (w, f) in r.get("acc", {}).items():
            a = acc.setdefault(k, [0, 0])
            a[0] += w
            a[1] += f
        source.update(r.get("source", {}))
    return {k: (v[0], v[1]) for k, v in acc.items()}, dict(source)


# ── dispatch (injected player factory → offline-testable) ──────────────────────
async def _eval_specs(candidate, prev_best, team_chooser, specs: List[EvalSpec], *,
                      battle_timeout: Optional[float], async_workers: int,
                      build_players: Callable, live_dir=None, save_replays: bool = False,
                      port: Optional[int] = None):
    """Play every EvalSpec (bounded to ``async_workers`` concurrent battles in this process) and
    tally ``(wins, finished)`` per opponent kind + the decision-source counts. A build error skips
    THAT chunk (not the whole worker batch)."""
    acc: dict = {}
    source: Counter = Counter()

    async def _run(spec: EvalSpec):
        acc.setdefault(spec.kind, [0, 0])
        try:
            model_player, opp = build_players(candidate, prev_best, team_chooser, spec,
                                              live_dir, save_replays, port=port)  # 22f: pool server
        except Exception:
            log.warning("mp eval player-build failed (vs %s) — skipping chunk.",
                        spec.kind, exc_info=True)
            return
        try:
            w, f = await play_pairing(model_player, opp, spec.n,
                                      battle_timeout=battle_timeout, label=spec.kind)
            # A backstop-forfeit (forced-switch loop-guard → ForfeitBattleOrder) is an engineering
            # escape, NOT a skill result, yet poke-env scores it as a finished WIN for the other side.
            # Discard such battles from BOTH numerator and denominator so they don't bias the gate: an
            # OPP (champion) forfeit is otherwise a spurious candidate WIN — a ONE-DIRECTIONAL push
            # toward PROMOTE that poisons the frozen-champion lineage — and a CANDIDATE forfeit a
            # spurious loss. Collection drops these via drop_fallback_pairs (mp_collect ~170); eval has
            # no trajectory, so adjust the (w, f) tally here. `_forfeited_tags` is fresh per chunk
            # (players are rebuilt per spec), deduped one-entry-per-battle (live_vgc_base ~440), and the
            # two sides' sets are battle-disjoint (the first forfeit ends the battle). `_forfeited_tags`
            # is tagged at DECISION time (when ForfeitBattleOrder is returned), while `w` only counts a
            # SERVER-ACKED win, so in the rare stall-abandon window (an opp forfeit issued but wedged, then
            # folded into the FINISHED delta as a non-win by the watchdog) opp_ff can exceed the reflected
            # wins. discount_forfeits clamps non-negative. SHARED with the single-process gauntlet so the
            # two eval paths can't drift (#01).
            w, f = discount_forfeits(w, f, model_player, opp)
            acc[spec.kind][0] += w
            acc[spec.kind][1] += f
        finally:
            source.update(getattr(model_player, "_source_counts", {}) or {})
            for k, v in (getattr(model_player, "_tp_source", {}) or {}).items():
                source[f"tp_{k}"] += v                       # team-preview tally (#4)
            await close_players(model_player, opp)

    await run_jobs([lambda s=s: _run(s) for s in specs], workers=async_workers)
    return {"acc": {k: (v[0], v[1]) for k, v in acc.items()}, "source": dict(source)}


def candidate_overrides(team_chooser):
    """2026-10-03 diagnostic knob for the CANDIDATE side only (``panel_eval --candidate-tp`` sets it as an env
    var, so every spawned worker sees it; unset = byte-identical). ``VD_EVAL_CANDIDATE_TP``: ``none`` = no team
    picker → the first-4 roster heuristic (what the self-play LEARNER uses: both collection paths build it
    without a team chooser), a path = that picker. Returns the candidate's team-chooser path."""
    import os as _os
    tp = (_os.environ.get("VD_EVAL_CANDIDATE_TP") or "").strip()
    return team_chooser if not tp else (None if tp.lower() == "none" else tp)


def _build_eval_players_real(candidate, prev_best, team_chooser, spec: EvalSpec,
                             live_dir=None, save_replays: bool = False, port: Optional[int] = None):
    """The real per-kind eval players (poke-env). Mirrors ``run_gauntlet``'s ``_run`` exactly:
    a model player on the candidate vs a scripted/prev_best opponent, account names keyed to the
    global uid AND ``spec.gen`` (22d) so they're unique across worker processes AND across
    generations. ``live_dir`` (#18b) makes the model player publish its eval match to the
    spectate feed."""
    import v_dance.play.run_local_battle as R
    from v_dance.eval.gauntlet import _make_opponent, eval_replay_routing, _ckpt_gen
    uid = spec.uid
    model_team = R.load_team(R.resolve_team_path(spec.team_a))
    opp_team = R.load_team(R.resolve_team_path(spec.team_b))
    model_name, opp_name = eval_account_names(spec.kind, uid, salt=gen_salt(spec.gen))
    # task E: file the saved replay under eval/<kind>/ (scripted) or eval/league/ (gen-vs-gen),
    # named gen<N>_vs_<kind|genM>; the live spectate JSON stays flat in live_dir (dashboard).
    if spec.opp_ckpt:                                  # PANEL / HELD-OUT: a fixed checkpoint opponent
        subdir, label = "panel", f"gen{_ckpt_gen(candidate)}_vs_{spec.kind.split(':', 1)[-1]}"
    else:
        subdir, label = eval_replay_routing(spec.kind, _ckpt_gen(candidate),
                                            opp_ref=(prev_best if spec.kind == "prev_best" else None))
    rdir = str(Path(live_dir) / subdir) if (live_dir and save_replays) else None
    cand_tc = candidate_overrides(getattr(spec, "cand_tp", None) or team_chooser)
    # 2026-10-04: trace=False — eval players write no per-turn trace (nothing reads them; panel_eval's re-used
    # names grew those files to 200-330 MB and slowed every later re-test call)
    model_player = R.make_player(model_name, model_team, model_path=candidate,
                                 team_chooser_path=cand_tc,
                                 live_dir=live_dir, save_replays=save_replays,
                                 replay_dir=rdir, replay_label=label, port=port, trace=False)
    # 2026-10-03: a past self (prev_best / the champion mirror, or a run ckpt on the panel) plays with ITS co-trained
    # picker when it has one (picker-in-the-loop runs); every other opponent keeps the shared picker.
    from v_dance.selfplay.tp_learning import paired_tp_for
    if spec.opp_ckpt:
        opp = R.make_player(opp_name, opp_team, model_path=spec.opp_ckpt,
                            team_chooser_path=(paired_tp_for(spec.opp_ckpt) or team_chooser), port=port,
                            trace=False)
    else:
        opp = _make_opponent(spec.kind, opp_name, opp_team, model_path=prev_best,
                             team_chooser_path=((paired_tp_for(prev_best) if prev_best else None) or team_chooser),
                             port=port, trace=False)
    return model_player, opp


# ── stateless spawn-worker entry ───────────────────────────────────────────────
def eval_worker(payload):
    """Spawn-worker entry: play the assigned EvalSpecs against the SHARED server and return the
    picklable ``{"acc": {kind:(w,f)}, "source": {...}}`` tally. ``payload`` =
    ``(candidate, prev_best, team_chooser, specs, battle_timeout, async_workers)`` — all picklable
    (paths + EvalSpecs). The candidate / prev_best load straight from disk (no weight handoff)."""
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU-only worker
    import asyncio
    import logging as _logging
    import torch
    torch.set_num_threads(1)
    _logging.getLogger("poke_env").setLevel(_logging.ERROR)
    _logging.getLogger("websockets").setLevel(_logging.ERROR)
    candidate, prev_best, team_chooser, specs, battle_timeout, async_workers, live_dir, save_replays, port = payload
    return asyncio.run(_eval_specs(
        candidate, prev_best, team_chooser, specs, battle_timeout=battle_timeout,
        async_workers=async_workers, build_players=_build_eval_players_real,
        live_dir=live_dir, save_replays=save_replays, port=port))


# ── main-process orchestration ─────────────────────────────────────────────────
def eval_with_pool(candidate, *, opponents, team_pool, battles_per_opponent: int, team_chooser,
                   submit_fn: Callable, prev_best=None, mirror_battles: Optional[int] = None,
                   matchup_seed: int = 0, battle_timeout: Optional[float] = 90.0,
                   n_procs: int = 4, async_per_proc: int = 3,
                   live_dir=None, save_replays: bool = False, generation: int = 0, ports=None,
                   own_team=None, panel: Optional[dict] = None, panel_battles: int = 0,
                   panel_team_pool=None, panel_games_per_pairing: int = 4, panel_own_team=None,
                   candidate_team_chooser=None, panel_pins: Optional[dict] = None,
                   heldout: Optional[dict] = None, heldout_battles: int = 0, heldout_own_team=None,
                   heldout_pins: Optional[dict] = None):
    """Multiprocess analogue of ``gauntlet.run_gauntlet`` (task #19). Pre-validates the candidate
    (+ prev_best) load LOUDLY in main, plans + partitions the gauntlet descriptors, ships them to
    the pool via the injected ``submit_fn`` (``pool.submit(payloads, worker_fn=eval_worker)``), and
    merges the tallies. Returns ``({kind: (wins, finished)}, source_counts)`` — the caller computes
    ``model_elo``. ``submit_fn`` is injected so this is offline-tested without a pool/server."""
    import v_dance.play.model_io as model_io
    model_io.load_bc_policy(str(candidate))          # fail LOUD before fanning out (3c.3b lesson)
    if prev_best:
        model_io.load_bc_policy(str(prev_best))
    specs = build_eval_specs(opponents, team_pool, battles_per_opponent,
                             matchup_seed=matchup_seed, mirror_battles=mirror_battles,
                             gen=generation, own_team=own_team,
                             n_ways=max(1, int(n_procs) * int(async_per_proc)))
    panel_kinds = []
    if panel and int(panel_battles) > 0:
        for p in panel.values():
            model_io.load_bc_policy(str(p))            # a broken panel ckpt fails LOUD, not as 0/0 games
        specs += build_panel_specs(panel, panel_team_pool or team_pool, int(panel_battles),
                                   matchup_seed=matchup_seed, gen=generation,
                                   uid_start=max((s.uid for s in specs), default=0),
                                   games_per_pairing=panel_games_per_pairing, own_team=panel_own_team,
                                   pins=panel_pins)
        panel_kinds = [PANEL_PREFIX + str(n) for n in panel]
    if heldout and int(heldout_battles) > 0:          # 2026-10-05 B5b: the held-out panel, its own key group
        for p in heldout.values():
            model_io.load_bc_policy(str(p))
        specs += build_panel_specs(heldout, panel_team_pool or team_pool, int(heldout_battles),
                                   matchup_seed=matchup_seed + 7_000_000, gen=generation,
                                   uid_start=max((s.uid for s in specs), default=0),
                                   games_per_pairing=panel_games_per_pairing, own_team=heldout_own_team,
                                   pins=heldout_pins, prefix=HELDOUT_PREFIX)
        panel_kinds += [HELDOUT_PREFIX + str(n) for n in heldout]
    if candidate_team_chooser:                       # 2026-10-03: the candidate plays with ITS picker (the pair)
        model_io.load_team_chooser(str(candidate_team_chooser))   # a broken picker fails LOUD in main
        for s in specs:
            s.cand_tp = str(candidate_team_chooser)
    batches = partition_specs(specs, n_procs)
    pb = str(prev_best) if prev_best else None
    tc = str(team_chooser) if team_chooser else None
    ld = str(live_dir) if live_dir else None
    # 22f: spread the eval worker batches round-robin across the pool servers (batch i -> ports[i%K]).
    _ports = [int(p) for p in ports] if ports else None
    payloads = [(str(candidate), pb, tc, batch, battle_timeout, async_per_proc, ld,
                 bool(save_replays), (_ports[i % len(_ports)] if _ports else None))
                for i, batch in enumerate(batches)]
    results, source = merge_eval_results(submit_fn(payloads, worker_fn=eval_worker))
    for kind in list(opponents) + panel_kinds:
        results.setdefault(kind, (0, 0))             # a fully-dropped opponent reads 0/0, not absent
    return results, source

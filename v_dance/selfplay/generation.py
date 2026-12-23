"""Generation loop — collect -> update -> gauntlet eval -> promotion gate -> admit
(task 3c.3).

One GENERATION = collect a self-play batch (league opponents) -> a PPO update (critic
warm-up on the first) -> evaluate the candidate on the gauntlet (>=4 teams, side-balanced)
-> a STATISTICAL promotion gate (docs/ppo_reward_design.md sec 16: admit only when the
candidate beats the current best by MORE than noise) -> on pass: league.admit + best
pointer; on a significant regression: revert (collapse recovery, optimisers reset too).

The orchestration (``run_generation``) takes the live steps as INJECTED callables
(``collect_fn`` / ``eval_fn`` / ``save_fn`` / ``restore_fn``), so the
WHOLE loop — gate, promotion, league admission, history, Elo curve — is unit-tested
offline with fakes, while the real wiring (``collect_with_league`` over the validated
runner, ``gauntlet_eval`` over ``gauntlet.run_gauntlet``) is exercised by the live smoke.

The promotion gate is a two-proportion test on the scripted-ladder win-rate: promote when
the lower bound of the win-rate-delta CI clears ``min_delta`` (so noise can't promote),
revert when the upper bound is below ``-min_delta`` (a real regression), else hold.
"""
from __future__ import annotations

import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
from v_dance.selfplay.league import OpponentLeague, opp_key
# The GATE + history bookkeeping live in gate.py (pure, offline-tested). Re-exported here so
# existing `from ...generation import promotion_gate / GenerationHistory / GateConfig / ...`
# imports keep working unchanged after the split (sec 16).
from v_dance.selfplay.gate import (  # noqa: F401,E402
    SCRIPTED_OPPONENTS, _two_prop_se, wilson_lower_bound, wilson_upper_bound,
    GateConfig, promotion_gate, is_plateau, GateConfigV2, promotion_gate_v2,
    HoFConfig, cluster_hof_suspects, hall_of_fame_gate,
    aggregate_scripted, aggregate_prev_best, operator_alert, plateau_stop,
    PANEL_PREFIX, panel_pooled, panel_passed, panel_stop, best_panel_generation,
    HELDOUT_PREFIX, heldout_top,
    GenerationRecord, GenerationHistory, GenConfig,
)
# Phase-2 HoF LIVE orchestration (pure gate logic stays in gate.py); re-exported so existing
# `from ...generation import hof_eval` imports (test_hof_eval, scratch/_hof_smoke) keep working.
from v_dance.selfplay.hof import hof_eval, apply_hof_gate  # noqa: F401,E402

log = logging.getLogger(__name__)

# Controlled, side-balanced EVAL pool (sec 15): the gauntlet gate judges on THESE so a
# generation's measured strength isn't confounded by the random training team draw. This is
# a USER-CURATED archetype-spanning set (one per axis: rain, a mega core, Perish/balance,
# etc.) so the gate rewards archetype robustness, not just generic-team win-rate — kept to 6
# so FULL both-orientation coverage is cheap (6 teams => 30 pairs; --eval-battles auto-sizes
# to 2x that = 60/opp, ~180 eval games/gen). Training still sees all 71 teams.
DEFAULT_EVAL_TEAMS = (
    "Kronomono3", "Jonah_The_Juggernut", "Rain_Paradise", "Hojun_Y",
    "Justified_Mega_Gallade", "WolfeGlick",
)


# fs-monitor: per-gen EDGE events = every collection source where the model did NOT drive the
# decision (the live player records them in ``_source_counts``; surfaced to status.json so the rate
# is watchable). The edge set is DERIVED as the COMPLEMENT of the model-driven sources (minus
# teampreview + bookkeeping) — so a NEW non-model fallback label is captured AUTOMATICALLY, no hand-
# list to drift. ``_FS_MONITOR_KEYS`` is only the preferred DISPLAY ORDER + a STABLE core (always
# present, seeded 0) so status.json's schema is gen-stable.
#   forced_default       turn → /choose default (empty legal mask / cross-slot switch collision —
#                        only a codec-inexpressible forced move, e.g. Struggle, remained)
#   retry                a rejected order was replaced by a RANDOM legal perturbation that executed
#   retry_default        a rejected-order retry storm was exhausted → /choose default
#   forced_switch_escape a forceSwitch loop was broken with /choose default
#   forfeit              a forceSwitch loop was broken by FORFEITING the battle (model backstop)
#   abandon_forfeit      a STALLED chunk was abandoned: the watchdog /forfeit'd its hung battles
#   forced_switch        a post-faint replacement fell back to the RANDOM picker (model returned none)
#   rejected_resample    a rejected order was resampled to a fresh legal MODEL action
#   model_error          a model inference call threw → deterministic first-legal fallback executed
#   no_model             no model loaded → deterministic first-legal fallback (defence-in-depth)
_FS_MONITOR_KEYS = ("forced_default", "retry", "retry_default", "forced_switch_escape",
                    "forfeit", "abandon_forfeit", "forced_switch", "rejected_resample",
                    "model_error", "no_model")
# Mirror of reward._MODEL_DRIVEN_SOURCES (kept LOCAL so this module stays torch-free for --dry-run;
# the set is stable — the complement is what makes the monitor robust to new edge labels).
_MODEL_DRIVEN_SOURCES = ("model", "forced_switch_model")
# Non-edge source keys excluded from the complement: model-driven decisions + bookkeeping counters.
# audit: `rejected_resample` is BOOKKEEPING (incremented alongside a re-sampled MODEL pick whose executed
# action is still model-driven, per reward._NON_DECISION_COUNTERS) — it is NOT an edge event, so a benign
# Choice-lock/Encore resample burst must not inflate the fs-monitor 'edge event' tally. (abandon_forfeit IS
# a real edge event with its own _FS_MONITOR_KEYS slot, so it is deliberately NOT excluded here.)
# `finalize_failed` is POST-GAME bookkeeping (a dropped game, per reward._NON_DECISION_COUNTERS), NOT a
# per-turn engineering escape, so it too is excluded here to match the model-driven classification (audit 2026-06-30).
_NON_EDGE_SOURCE_KEYS = frozenset(_MODEL_DRIVEN_SOURCES) | {"rejected_resample", "games", "finalize_failed"}


def fs_monitor_counts(sources: dict) -> dict:
    """The per-gen edge-event tally: every NON-model-driven source in ``sources`` (the COMPLEMENT of
    the model-driven set, minus teampreview ``tp_*`` and bookkeeping), with a ``total``. The known
    keys are always present (seeded 0) for a stable status.json schema; any NEW non-model label is
    captured too (so the monitor can't silently drop a future fallback source)."""
    fs = {k: 0 for k in _FS_MONITOR_KEYS}                      # stable core, seeded 0
    for k, v in (sources or {}).items():
        k = str(k)
        # belief_* are DIAGNOSTIC feed counters (A3), not edge events — skip like tp_*.
        if k in _NON_EDGE_SOURCE_KEYS or k.startswith("tp_") or k.startswith("belief_"):
            continue
        fs[k] = int(v or 0)                                    # known OR newly-seen non-model source
    fs["total"] = sum(fs.values())                            # fs holds only edge keys at this point
    return fs


# ── generation orchestration ──────────────────────────────────────────────────
def run_generation(
    actor_critic, trainer, league: OpponentLeague, history: GenerationHistory, *,
    collect_fn: Callable, eval_fn: Callable, save_fn: Callable,
    restore_fn: Optional[Callable] = None, cleanup_fn: Optional[Callable] = None,
    hof_eval_fn: Optional[Callable] = None,
    status=None, cfg: GenConfig = GenConfig(), keep_fn: Optional[Callable] = None,
    heldout_fn: Optional[Callable] = None,
) -> dict:
    """Run ONE generation. Injected live steps:
      * ``collect_fn(actor_critic, league, gen) -> (trajectories, source_counts)``
      * ``save_fn(actor_critic, gen) -> candidate_path``
      * ``eval_fn(candidate_path, prev_best_path) -> (results{opp:(wins,n)}, model_elo)``
        (``prev_best_path`` is None at gen 0; when given, the eval adds a ``"prev_best"``
        head-to-head so the gate has the non-saturating best-self anchor)
      * ``restore_fn(actor_critic, best_path)`` (on a collapse REVERT)
    The KL-to-BC anchor stays STATIC at gen-0 BC (preserves rare tactics, docs sec 12); the
    old ``refresh_phi_fn`` promote-hook is removed — it was never wired into the live run and
    moving the anchor would weaken that preservation. Returns a report; appends to ``history``."""
    gen = history.generation

    trajectories, sources = collect_fn(actor_critic, league, gen)
    # T3.1: drop FALLBACK trajectories (loop-guard backstop-forfeits) + their mislabeled zero-sum
    # mirror, by battle_id, before they reach PPO (a forfeited battle is an engineering escape, not a
    # game — rewarding either side corrupts credit assignment, sec 1). reward.py is torch-free.
    from v_dance.rl.reward import drop_fallback_pairs, model_driven_fraction  # noqa: E402
    _n0 = len(trajectories)
    trajectories = drop_fallback_pairs(trajectories)
    if len(trajectories) != _n0:
        log.warning("gen %d: dropped %d FALLBACK/mirror trajectories (backstop-forfeits)",
                    gen, _n0 - len(trajectories))
    # T3.2: MODEL-DRIVEN% guard (sec 1) the live path previously never ran. SOFT by design: a strict
    # 0.99 hard-fail would crash the run on benign forced-default turns (recharge / Struggle / Choice-
    # lock all legitimately count as non-model, and rejected-resamples over-count). So WARN below 0.95
    # and HARD-FAIL only on a CATASTROPHIC drop (< 0.75) = a genuine desync flood corrupting the corpus.
    _md = model_driven_fraction(sources)
    if _md < 0.95:
        log.warning("gen %d: MODEL-DRIVEN%% %.3f < 0.95 — watch the forced-default/desync rate "
                    "(sources=%s)", gen, _md, dict(sources))
    assert _md >= 0.75, (
        f"gen {gen}: MODEL-DRIVEN% {_md:.3f} < 0.75 — self-play corpus corrupted by a desync flood "
        f"(sources={dict(sources)}); aborting before PPO trains on garbage (sec 1)")
    # fs-monitor: surface this gen's force-switch / forced-default / forfeit edge tally (was computed
    # by the live player + aggregated across workers, then discarded) into status.json so the rate is
    # watchable instead of buried in the log.
    fs_counts = fs_monitor_counts(sources)
    if status is not None:
        status.set_gen_counts(fs_counts)
        status.phase("updating", generation=gen)
    if gen == 0 and cfg.warmup_updates > 0 and trajectories:
        trainer.warmup_critic(trajectories, cfg.warmup_updates)
        # #23 FIX: the warm-up just migrated the critic OFF the BC value scale, so each step's
        # COLLECTION-time value (the pre-warmup BC estimate) is now stale as BOTH the value-clip
        # trust-region anchor (old_value_pm in ppo._value_loss) AND the GAE baseline for the
        # ppo_update below. Rebase the stored values onto the post-warmup critic so gen-0 behaves
        # like gen-N (old_value == the critic at the start of the update). gen-0-only.
        trainer.rebase_values(trajectories)
    update_stats = trainer.ppo_update(trajectories) if trajectories else {"halted": False}
    if status is not None:
        status.set_update(update_stats)

    candidate = save_fn(actor_critic, gen)
    if status is not None:
        status.phase("evaluating", generation=gen)
    # The v2 frozen-champion gate's PRIMARY signal is the head-to-head vs the FROZEN champion
    # (sec 16), so the mirror runs whenever there's a champion to beat (None at gen 0).
    # --no-prev-best skips it → the gate can then only hold/collapse (a 'freeze past gen 0' mode).
    pb_path = history.best_path if cfg.gate.use_prev_best else None
    results, elo = eval_fn(candidate, pb_path)
    sw, sg = aggregate_scripted(results)
    pbw, pbg = aggregate_prev_best(results)
    panel = {k[len(PANEL_PREFIX):]: (int(w), int(f)) for k, (w, f) in results.items()
             if str(k).startswith(PANEL_PREFIX)} or None
    heldout = {k[len(HELDOUT_PREFIX):]: (int(w), int(f)) for k, (w, f) in results.items()   # 2026-10-05 B5b
               if str(k).startswith(HELDOUT_PREFIX)} or None
    mirror_rate = (pbw / pbg) if pbg else None
    have_champion = history.best_path is not None

    # Record this gen's observed mirror win-rate BEFORE the gate so the plateau detector's
    # window INCLUDES the current generation (advance_champion / revert reset it below).
    history.record_h2h(mirror_rate)

    verdict, gate_stats = promotion_gate_v2(
        scripted_wins=sw, scripted_games=sg, high_water=history.scripted_high_water,
        mirror_wins=pbw, mirror_games=pbg, h2h_history=history.h2h_history,
        have_champion=have_champion, cfg=cfg.gate_v2)
    # Phase 2 (P2.4): the HoF breadth veto runs ONLY on a PROMOTE — require the candidate to also
    # not-lose to its past champions (the lineage-cycle guard). A REJECT downgrades promote->hold
    # (reason 'hof_reject'); the candidate is STILL admitted below as a non-champion league opponent.
    # No-op when the HoF is disabled / no runner is injected (offline tests + --dry-run).
    verdict, hof_reason, hof_stats = apply_hof_gate(
        verdict, gate_stats.get("reason"), candidate_path=candidate, league=league,
        history=history, cfg=cfg.hof, hof_eval_fn=hof_eval_fn)
    promoted = verdict == "promote"
    if status is not None:
        status.set_update(update_stats, last_verdict=verdict)
    # Admission is DECOUPLED from champion promotion (sec 16): admit EVERY COMPETENT gen as a
    # frozen league opponent (not just promotes) so PFSP diversity keeps growing while the
    # champion holds — but NOT a collapsed/reverted policy (gate on competence). Champions are
    # tagged so the diversity-aware eviction never drops them.
    if verdict != "revert":
        league.admit(f"gen{gen}", candidate, gen, elo if elo is not None else 1000.0,
                     is_champion=promoted)
    if promoted:
        league.latest_path = candidate
        league.reset_pfsp()                     # latest changed → reset stale PFSP weighting
        # raise Wilson high-water; reset h2h; step the champion-lineage Elo by the mirror gain
        history.advance_champion(candidate, (sw, sg), mirror_rate=mirror_rate,
                                 base_elo=elo if elo is not None else 1000.0)
    elif verdict == "revert" and restore_fn is not None and history.best_path is not None:
        restore_fn(actor_critic, history.best_path)   # collapse recovery (optimisers reset too)
        league.reset_pfsp()
        history.h2h_history = []                 # abandon the climb (restored policy == champion)

    # 2026-10-01: a generation that BEAT THE PANEL is copied out (``keep_fn``) BEFORE the revert cleanup below and
    # before any later league eviction can delete it (league run 2 lost gen 21, a panel pass, exactly that way).
    if keep_fn is not None and panel and panel_passed(panel):
        try:
            keep_fn(candidate, gen)
        except Exception:
            log.warning("could not keep the panel-passing candidate %s", candidate, exc_info=True)

    # T4.2: a REVERTED candidate gen{N}.pt was written by save_fn but never admitted to the league, so
    # cleanup_fn (which only deletes EVICTED league snapshots) never reaches it → a ~21MB orphan per
    # collapse-revert. Unlink it here (live run only; guarded to never touch the restored champion).
    if (verdict == "revert" and cleanup_fn is not None and candidate
            and str(candidate) != str(history.best_path)):
        try:
            Path(candidate).unlink(missing_ok=True)
        except OSError:
            log.debug("could not unlink reverted candidate %s", candidate, exc_info=True)

    # Bound the league (between gens — safe vs in-flight chunk id lookups); cleanup_fn (live
    # only) deletes the evicted checkpoint files (champions are kept, so the rollback target
    # and the manifest/resume references survive).
    evicted = league.prune(cfg.league_cap, cfg.keep_recent)
    if cleanup_fn is not None and evicted:
        cleanup_fn(evicted)

    rec = GenerationRecord(generation=gen, n_trajectories=len(trajectories),
                           scripted_wins=sw, scripted_games=sg, model_elo=elo,
                           verdict=verdict, promoted=promoted, update_stats=update_stats,
                           champion_elo=history.champion_elo, hof=hof_stats, reason=hof_reason,
                           panel=panel, heldout=heldout)
    history.add(rec)
    # 2026-10-05 B5b: a generation entering the held-out TOP 3 is copied out of the evictable league (heldout_fn)
    if heldout_fn is not None and heldout and gen in [g for g, *_ in heldout_top(history)]:
        try:
            heldout_fn(candidate, gen)
        except Exception:
            log.warning("could not keep the held-out top-3 candidate %s", candidate, exc_info=True)
    return {"generation": gen, "verdict": verdict, "promoted": promoted,
            "reason": hof_reason, "panel": panel, "heldout": heldout,
            "scripted_win_rate": (sw / sg) if sg else None, "model_elo": elo,
            "champion_elo": history.champion_elo, "mirror_win_rate": mirror_rate,
            "league_size": len(league.snapshots), "gate": gate_stats, "hof": hof_stats,
            "n_trajectories": len(trajectories), "update_stats": update_stats,
            "fs_monitor": fs_counts}


def print_generation_report(rep: dict) -> None:
    wr = rep["scripted_win_rate"]
    wr_s = f"{wr*100:.1f}%" if wr is not None else "n/a"
    elo_s = f"{rep['model_elo']:.0f}" if rep["model_elo"] is not None else "n/a"
    mwr = rep.get("mirror_win_rate")
    mwr_s = f" | h2h {mwr*100:.0f}%" if mwr is not None else ""
    celo = rep.get("champion_elo")
    celo_s = f" champElo {celo:.0f}" if celo is not None else ""
    reason = rep.get("reason")
    reason_s = f" ({reason})" if reason and reason != "hold" else ""
    print(f"  gen {rep['generation']:>2} | {rep['n_trajectories']:>4} trajs | "
          f"scripted {wr_s:>6}{mwr_s} | Elo {elo_s:>5}{celo_s} | {rep['verdict'].upper():7s}{reason_s} | "
          f"league={rep['league_size']}")
    if rep.get("panel"):
        w, f = panel_pooled(rep["panel"])
        per = "  ".join(f"{n} {pw}/{pf}" for n, (pw, pf) in rep["panel"].items())
        print(f"        PANEL {w}/{f} = {w / f * 100 if f else 0:.1f}%"
              f" {'BEATS THE PANEL' if panel_passed(rep['panel']) else '(not above 50 % yet)'} | {per}")
    if rep.get("heldout"):                            # 2026-10-05 B5b: the held-out panel (the bundle's yardstick)
        w, f = panel_pooled(rep["heldout"])
        per = "  ".join(f"{n} {pw}/{pf}" for n, (pw, pf) in rep["heldout"].items())
        print(f"        HELD-OUT {w}/{f} = {w / f * 100 if f else 0:.1f}% | {per}")
    if rep.get("drill"):                               # 2026-10-02: the drill scoreboard
        from v_dance.selfplay.drills import format_gen_line
        print("        " + format_gen_line(rep["drill"]))
    # fs-monitor: only surface the edge tally when something actually fired (keeps the happy path quiet).
    # Display-order keys first, then any dynamically-captured non-model label not in the known set.
    fs = rep.get("fs_monitor") or {}
    if fs.get("total"):
        keys = [k for k in _FS_MONITOR_KEYS if fs.get(k)]
        keys += [k for k in fs if k not in _FS_MONITOR_KEYS and k != "total" and fs.get(k)]
        parts = ", ".join(f"{k}={fs[k]}" for k in keys)
        print(f"        fs-monitor: {fs['total']} edge event(s) — {parts}")


# ── live wiring (reuses the validated runner + gauntlet; USER runs the smoke) ──
def build_collection_chunks(league, team_pool, n_games, *, chunk_size, matchup_seed, seed,
                            own_team=None, own_mirror_frac: float = 0.2, opp_weights=None):
    """Plan collection as a FLAT list of independent chunk descriptors (3c.8c) — one per
    (team-matchup, league-opponent) battle group, each with a unique ``uid`` for
    collision-free account names. Built sequentially (league sampling + uid assignment are
    race-free here) so the chunks can then run with BOUNDED CONCURRENCY. With a large team
    pool ``team_matchups`` yields one battle per matchup, so each chunk is ~1 battle and the
    parallelism is ACROSS pairings (the real lever) — NOT within a single pairing. Pure (no
    poke-env). ``own_team`` (W2, 2026-09-03): the own seat on ``team_a`` every chunk, with
    ``own_mirror_frac`` mirrors and the opponent seat drawn by ``opp_weights``."""
    import numpy as np
    from v_dance.eval.gauntlet import collection_pairings
    rng = np.random.default_rng(seed)
    chunks = []
    uid = 0
    for team_a, team_b, n in collection_pairings(team_pool, n_games, seed=matchup_seed,
                                                 own_team=own_team,
                                                 own_mirror_frac=own_mirror_frac,
                                                 opp_weights=opp_weights):
        remaining = n
        while remaining > 0:
            cn = min(chunk_size, remaining)
            remaining -= cn
            uid += 1
            spec = league.sample(rng)
            tb = league.opponent_team(spec, team_b, rng) if hasattr(league, "opponent_team") else team_b
            chunks.append({"team_a": team_a, "team_b": tb, "cn": cn, "spec": spec, "uid": uid})
    return chunks


async def collect_with_league(actor_critic, league: OpponentLeague, n_games: int, *,
                              team_pool, tau: float = 1.0, seed: int = 0,
                              matchup_seed: int = 0, chunk_size: int = 10,
                              n_workers: int = 1, stop_check=None,
                              battle_timeout: Optional[float] = 90.0, team_chooser=None,
                              status=None, live_dir=None, save_replays: bool = False,
                              name_salt: str = "", own_team=None,
                              own_mirror_frac: float = 0.2, opp_weights=None):
    """Collect ``n_games`` self-play games against LEAGUE-sampled opponents (assumes the
    Showdown server is already up — the caller manages it). Each chunk draws one opponent:
      * latest    -> SelfPlayVGCPlayer(ac) on both seats; collect BOTH trajectories (both
                     on-policy, both trained);
      * snapshot  -> our recorder vs a FROZEN checkpoint player; collect OUR trajectory only
                     and record the latest-vs-snapshot outcome for PFSP;
      * scripted  -> our recorder vs a gauntlet anchor; collect OUR trajectory only.
    ``n_workers`` (3c.8c / task #13) bounds how many distinct (matchup, opponent) chunks run
    CONCURRENTLY via the shared runner (``play.parallel_battles.run_jobs``) — the dominant
    throughput lever (sec 20): collection is latency/Node-bound, so overlapping pairings hide
    each other's websocket round-trips. ``stop_check`` drains the queued chunks on a soft stop.
    Returns ``(trajectories, source_counts)`` — a flat list ready for the trainer."""
    import logging as _logging
    from collections import Counter

    import v_dance.play.run_local_battle as R
    from poke_env import AccountConfiguration
    from v_dance.play import parallel_battles as PB
    from v_dance.play.live_vgc_base import _norm_tag   # #4: match the opponent's forfeit-tag key
    from v_dance.eval.gauntlet import _make_opponent
    from v_dance.selfplay.game_runner import SelfPlayVGCPlayer
    from v_dance.rl.collector import align_paired_trajectories

    chunks = build_collection_chunks(league, team_pool, n_games, chunk_size=chunk_size,
                                     matchup_seed=matchup_seed, seed=seed, own_team=own_team,
                                     own_mirror_frac=own_mirror_frac, opp_weights=opp_weights)
    trajectories: list = []
    source_counts: Counter = Counter()
    prog = {"games": 0, "won": 0, "decided": 0}    # live progress (3c.6e-3)

    def _sp(team, who, uid, cn, name, live=None):
        return SelfPlayVGCPlayer(
            actor_critic, tau=tau, sample_seed=seed + (who * 10_000) + uid, live_dir=live,
            save_replays=save_replays,
            replay_path=_REPO_ROOT / "artifacts" / "replay_buffer" / f"{name}.jsonl",
            account_configuration=AccountConfiguration(name, None),
            battle_format=R.BATTLE_FORMAT, team=team, max_concurrent_battles=max(1, cn),
            log_level=_logging.WARNING)

    async def _run_chunk(d):
        # Bounded concurrency + the soft-stop drain are owned by the shared runner (run_jobs)
        # below; distinct (matchup, opponent) battles overlap so each one's websocket round-trips
        # hide the others' — collection is latency/Node-bound, not compute-bound (the dominant
        # lever, sec 20). The shared-state mutations in `finally` run synchronously (no await
        # between them), so they're atomic under asyncio interleaving.
        ta = R.load_team(R.resolve_team_path(d["team_a"]))
        tb = R.load_team(R.resolve_team_path(d["team_b"]))
        cn, spec, uid = d["cn"], d["spec"], d["uid"]
        kind = spec[0]
        # 22d: gen-keyed account names (name_salt = str(gen)) so a stale server-side challenge
        # from one gen can't collide with the next gen's reuse of the same uid.
        opp_ref = spec[1] if kind == "scripted" else None
        our_name, opp_name = PB.collect_account_names(kind, uid, salt=name_salt, opp_ref=opp_ref)
        our = _sp(ta, 0, uid, cn, our_name, live=live_dir)   # #18: our recorder publishes the room+log
        if kind == "latest":
            opp = _sp(tb, 1, uid, cn, opp_name)              # opp shares the same battle_tag; one writer is enough
        elif kind == "snapshot":
            opp = R.make_player(opp_name, tb, model_path=spec[1].path,
                                team_chooser_path=team_chooser, max_concurrent_battles=max(1, cn))
        elif kind == "clone":                             # league P1: a behaviour-cloned human opponent
            opp = R.make_player(opp_name, tb, model_path=spec[1],
                                team_chooser_path=team_chooser, max_concurrent_battles=max(1, cn))
        else:   # scripted
            opp = _make_opponent(spec[1], opp_name, tb,
                                 max_concurrent_battles=max(1, cn))
        try:
            # play_pairing owns the per-chunk hung-battle watchdog; the broad except keeps a
            # non-timeout chunk failure (a build / desync error) from aborting the whole batch.
            await PB.play_pairing(our, opp, cn, battle_timeout=battle_timeout, label=f"vs {kind}")
        except Exception:
            log.warning("league collect chunk failed (vs %s) — continuing.", kind, exc_info=True)
        finally:
            source_counts.update(getattr(our, "_source_counts", {}) or {})
            our_trajs = our.finished_trajectories()
            # #4 (T3.1 extension): for a NON-recording opponent (snapshot / scripted), if IT backstop-
            # forfeited a battle, OUR +1 win there is spurious (an engineering escape, not real skill) —
            # tag our trajectory FALLBACK so drop_fallback_pairs discards it. kind=='latest' is already
            # handled: the opponent SelfPlayVGCPlayer marks its OWN trajectory FALLBACK and both
            # perspectives share battle_id.
            if kind != "latest":
                _opp_ff = getattr(opp, "_forfeited_tags", None)
                if _opp_ff:
                    for _t in our_trajs.values():
                        if _norm_tag(_t.meta.battle_id) in _opp_ff:
                            _t.meta.terminal_type = "fallback"
            trajectories.extend(our_trajs.values())
            if hasattr(league, "note_played"):                  # preflight coverage (finished games)
                league.note_played({opp_key(kind, spec[1] if kind in ("clone", "scripted") else None):
                                    len(our_trajs)})
            prog["games"] += cn
            for _t in our_trajs.values():
                if _t.meta.won is not None:
                    prog["decided"] += 1
                    prog["won"] += 1 if _t.meta.won else 0
            if status is not None:
                status.games(prog["games"], (prog["won"] / prog["decided"]) if prog["decided"] else None)
            if kind == "latest":
                source_counts.update(getattr(opp, "_source_counts", {}) or {})
                opp_trajs = opp.finished_trajectories()
                # Piece 3 (Level-A): align opp-action targets across the two perspectives of
                # each mirror game (shared battle_tag). In-place -> the our_trajs objects already
                # extended into `trajectories` above are updated too.
                align_paired_trajectories(our_trajs, opp_trajs)
                trajectories.extend(opp_trajs.values())
            elif kind == "snapshot":
                for traj in our_trajs.values():
                    # #1: a FALLBACK (opponent backstop-forfeit) game was already win=True but tagged
                    # fallback above so PPO drops it — it must NOT count as a real 'latest beat this
                    # snapshot' PFSP outcome either (it would bias pfsp_weights toward a phantom-beaten
                    # snapshot). Gate on is_trainable, same as the PPO buffer (getattr: offline fakes
                    # without the property stay trainable = old behavior).
                    if traj.meta.won is not None and getattr(traj.meta, "is_trainable", True):
                        league.record_result(spec[1].snapshot_id, bool(traj.meta.won))
            await PB.close_players(our, opp)

    # task #13: bounded-concurrency across pairings + soft-stop drain via the shared runner.
    await PB.run_jobs([lambda d=d: _run_chunk(d) for d in chunks],
                      workers=n_workers, stop_check=stop_check)
    return trajectories, dict(source_counts)


def gauntlet_eval(candidate_path, *, teams, team_chooser, battles: int = 30,
                  matchup_seed: int = 0, battle_timeout: Optional[float] = 90.0,
                  manage_server: bool = False, n_workers: int = 1,
                  prev_best_path: Optional[str] = None,
                  mirror_battles: Optional[int] = None, stop_check=None,
                  live_dir=None, save_replays: bool = False, name_salt: str = "",
                  own_team=None):
    """Evaluate a saved checkpoint on the scripted gauntlet (>=4 teams, side-balanced).
    Returns ``(results{opp:(wins,n)}, model_elo)``. ``n_workers`` (3c.8c) parallelises the
    eval the same way as collection so the promotion gate isn't the throughput bottleneck.

    When ``prev_best_path`` is given (the current accepted best), a ``"prev_best"`` mirror
    is added to the ladder so the gate gets a NON-SATURATING best-self anchor (the gauntlet
    already supports it via ``prev_best_ckpt``).  ``model_elo`` excludes the mirror, so the
    Elo stays scripted-calibrated; ``aggregate_prev_best`` reads the head-to-head."""
    import asyncio

    import v_dance.eval.gauntlet as GA
    import v_dance.play.model_io as model_io
    # Fail LOUD if the candidate won't load — otherwise each gauntlet player silently
    # falls back to a no-model picker and the promotion gate evaluates garbage (3c.3b bug).
    model_io.load_bc_policy(candidate_path)
    opponents = list(SCRIPTED_OPPONENTS)
    if prev_best_path:
        opponents.append("prev_best")
    results, _sources = asyncio.run(GA.run_gauntlet(
        opponents=opponents, team_pool=list(teams),
        battles_per_opponent=battles, ckpt=Path(candidate_path),
        prev_best_ckpt=Path(prev_best_path) if prev_best_path else None,
        team_chooser=Path(team_chooser), manage_server=manage_server,
        matchup_seed=matchup_seed, battle_timeout=battle_timeout, n_workers=n_workers,
        mirror_battles=mirror_battles, stop_check=stop_check,
        live_dir=live_dir, save_replays=save_replays, name_salt=name_salt,
        own_team=own_team))
    return results, GA.model_elo(results)


def _load_run_config(path, gen_dests) -> dict:
    """Load + validate a JSON run-config (``--config``). Sections: ``generation`` (any CLI
    flag, keyed by argparse dest — dashes->underscores; ``--format`` is ``battle_format``),
    ``ppo`` (PPOConfig), ``train`` (TrainConfig), ``gate`` (GateConfigV2 — the live
    frozen-champion gate). Unknown sections/keys FAIL LOUD with the valid keys listed (a typo
    must not silently no-op). Top-level keys starting with ``_`` (or ``comment``) are ignored,
    so you can annotate the file. Returns the parsed dict (absent sections just absent)."""
    import json
    import dataclasses
    from v_dance.rl.ppo import PPOConfig
    from v_dance.rl.trainer import TrainConfig
    from v_dance.selfplay.gate import GateConfigV2
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"[gen] --config: file not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"[gen] --config: invalid JSON in {p}: {exc}")
    if not isinstance(data, dict):
        raise SystemExit(f"[gen] --config: top level must be a JSON object, got {type(data).__name__}")
    valid = {
        "generation": set(gen_dests),
        "ppo": {f.name for f in dataclasses.fields(PPOConfig)},
        "train": {f.name for f in dataclasses.fields(TrainConfig)},
        "gate": {f.name for f in dataclasses.fields(GateConfigV2)},
    }
    for sec, body in data.items():
        if sec.startswith("_") or sec == "comment":
            continue                                       # free-form annotation keys
        if sec not in valid:
            raise SystemExit(f"[gen] --config: unknown section {sec!r} (valid: {sorted(valid)})")
        if not isinstance(body, dict):
            raise SystemExit(f"[gen] --config: section {sec!r} must be a JSON object")
        unknown = set(body) - valid[sec]
        if unknown:
            raise SystemExit(f"[gen] --config: unknown {sec} key(s) {sorted(unknown)}; "
                             f"valid: {sorted(valid[sec])}")
    return data


def _default_run_config(ap) -> dict:
    """Build the FULL default run-config dict (the inverse of ``_load_run_config``): the
    ``generation`` section = every argparse default (minus the launcher-control flags), and
    ``ppo``/``train``/``gate`` = the dataclass field defaults. Round-trips through
    ``_load_run_config`` (every key is valid by construction). Powers ``--dump-config`` and
    the launcher UI's schema/defaults."""
    import dataclasses
    from v_dance.rl.ppo import PPOConfig
    from v_dance.rl.trainer import TrainConfig
    from v_dance.selfplay.gate import GateConfigV2
    _SKIP = {"help", "config", "dump_config", "dry_run", "live", "wizard"}
    defaults = ap.parse_args([])
    gen = {}
    for a in ap._actions:
        if a.dest in _SKIP:
            continue
        v = getattr(defaults, a.dest, None)
        gen[a.dest] = list(v) if isinstance(v, tuple) else v

    def _fields(cls) -> dict:
        out = {}
        for f in dataclasses.fields(cls):
            if f.default is not dataclasses.MISSING:
                out[f.name] = f.default
            elif f.default_factory is not dataclasses.MISSING:   # type: ignore[attr-defined]
                try:
                    out[f.name] = f.default_factory()
                except Exception:
                    out[f.name] = None
            else:
                out[f.name] = None
        return out

    return {"generation": gen, "ppo": _fields(PPOConfig),
            "train": _fields(TrainConfig), "gate": _fields(GateConfigV2)}


def build_train_configs(*, kl_coef: Optional[float] = None, target_kl_bc: Optional[float] = None,
                        tau: float = 1.0, min_ev: Optional[float] = None,
                        gimmick_kl_weight: Optional[float] = None,
                        opp_aux_coef: Optional[float] = None,
                        target_kl_relax_per_gen: Optional[float] = None,
                        target_kl_max: Optional[float] = None,
                        ppo_overrides: Optional[dict] = None,
                        train_overrides: Optional[dict] = None):
    """Build the (PPOConfig, TrainConfig) for a live run with BC-prior PRESERVATION ON
    (task 3c.7a / docs sec 12 exploration-seeding item 1):

      * ``kl_coef > 0``  -> the ``+kl_coef·KL(BC||new)`` penalty keeps PPO from crushing
        the warm-started BC prior early (the rare-tactic clicks the human data already has).
      * ``target_kl_bc`` -> EARLY-HALT a generation whose policy drifts too far from BC
        (collapse guard, sec 2/10); a non-positive value disables the guard.
      * ``min_ev``       -> early-halt if the critic's explained variance collapses
        (value-surface guard); ``None`` disables it.
      * ``tau``          -> forced IDENTICAL into ``PPOConfig.tau`` so the PPO log-prob
        recompute matches the collection temperature (was a latent mismatch: ``--tau``
        reached collection but not the loss).

    Imported lazily so this module stays importable (``--dry-run``) without torch."""
    from v_dance.rl.ppo import PPOConfig
    from v_dance.rl.trainer import TrainConfig
    # #3 precedence for EVERY overlapping knob: an explicit CLI value (non-None here) WINS; else a
    # --config file value (in *_overrides) is KEPT; else the LAUNCHER default. The launcher default
    # differs from the dataclass default for kl_coef (0.5 vs 0.0) and target_kl_from_bc (0.15 vs None) —
    # both keep the BC-prior guards ON for a bare run — so those two are applied explicitly. Previously
    # the non-None CLI defaults UNCONDITIONALLY clobbered the file, silently no-opping a --config value.
    # (tau is always applied: it is the gen-0 collection temp, re-annealed per generation.)
    ppo_kw = dict(ppo_overrides or {})
    ppo_kw["tau"] = float(tau)
    if kl_coef is not None:
        ppo_kw["kl_coef"] = float(kl_coef)
    elif "kl_coef" not in ppo_kw:
        ppo_kw["kl_coef"] = 0.5
    if gimmick_kl_weight is not None:
        ppo_kw["gimmick_kl_weight"] = float(gimmick_kl_weight)
    if opp_aux_coef is not None:
        ppo_kw["opp_aux_coef"] = float(opp_aux_coef)

    train_kw = dict(train_overrides or {})
    if target_kl_bc is not None:
        train_kw["target_kl_from_bc"] = target_kl_bc if target_kl_bc > 0 else None
    elif "target_kl_from_bc" not in train_kw:
        train_kw["target_kl_from_bc"] = 0.15
    if min_ev is not None:
        train_kw["min_explained_variance"] = min_ev
    if target_kl_relax_per_gen is not None:
        train_kw["target_kl_relax_per_gen"] = float(target_kl_relax_per_gen)
    if target_kl_max is not None:
        train_kw["target_kl_max"] = target_kl_max
    ppo_cfg = PPOConfig(**ppo_kw)
    return ppo_cfg, TrainConfig(**train_kw)


def resolve_train_pool(spec, reg=None):
    """Expand the TRAINING-team spec into a concrete pool (task 3c.7b). ``["all"]`` (the
    default) or any spec containing ``"all"`` => the LEGAL teams for ``reg`` under
    ``teams/Champions/``; otherwise the given names/paths are used verbatim. Explicit
    specs need no torch / poke-env import (so the expansion is unit-testable offline).

    LEGALITY FILTER (``reg``): a run must only draw teams its FORMAT can field. M-A teams
    are legal in every Champions reg (M-A ⊆ M-B), but M-B teams carry M-B-only mons/items
    that an M-A server REJECTS. So an M-A run gets M-A teams only; an M-B run gets M-A + M-B.
    ``reg=None`` falls back to the active default format. (Fixes the "M-A run drew M-B teams"
    team-rejected popups.)"""
    spec = list(spec) if spec else ["all"]
    if any(str(s).lower() == "all" for s in spec):
        import v_dance.play.run_local_battle as R   # lazy: pulls poke_env
        from v_dance.formats import reg_token, default_format, known_formats
        fmt = reg or default_format()
        mine = reg_token(fmt)
        pool = set(R.discover_teams(reg=fmt))            # this reg's own subfolder
        # every OLDER reg's teams stay legal upward (M-A ⊆ M-B ⊆ M-C rosters; B5 2026-09-29
        # validated 111/112 M-A + M-B files legal in M-C). Tokens sort in reg order (regma < regmb < regmc).
        for f in known_formats():
            if reg_token(f) < mine:
                pool |= set(R.discover_teams(reg=f))
        return sorted(pool)
    return spec


def resolve_eval_pool(args):
    """The EVAL team set — the controlled teams the gate scores AND you spectate each gen.
    Priority: ``--teams`` (deprecated, overrides both) > ``--pick-eval-teams`` (native file
    explorer) > ``--eval-teams-dir`` (a folder) > ``--eval-teams`` (the controlled default).
    Then capped/sampled to ``--n-eval-teams`` (seeded by ``--seed``). Pick a strategy showcase
    (perish trap / sand / rain / sun) to watch the AI handle specific archetypes in the
    dashboard Spectate tab. The picker opens ONCE at launch."""
    import random
    if args.teams:                                       # deprecated explicit override (both pools)
        return list(args.teams)
    if getattr(args, "pick_eval_teams", False):
        import v_dance.play.run_local_battle as R
        pool = R.pick_team_files(R.CHAMPIONS_DIR)
        if not pool:
            print("[gen] no eval teams picked -> using the default controlled eval set.")
            pool = list(args.eval_teams)
    elif getattr(args, "eval_teams_dir", None):
        import v_dance.play.run_local_battle as R
        pool = R.discover_teams(root=Path(args.eval_teams_dir))
        if not pool:
            raise SystemExit(f"[gen] no team files found under --eval-teams-dir {args.eval_teams_dir}")
    else:
        pool = list(args.eval_teams)
    n = getattr(args, "n_eval_teams", None)
    if n and len(pool) > n:                              # sample N (seeded -> reproducible)
        pool = sorted(random.Random(args.seed).sample(pool, n))
    print(f"[gen] eval pool: {len(pool)} teams -> "
          f"{', '.join(Path(t).name for t in pool[:10])}{' ...' if len(pool) > 10 else ''}")
    return pool


def tau_for_generation(gen: int, tau_start: float, tau_end: float,
                       anneal_gens: int) -> float:
    """Collection temperature for generation ``gen`` (task 3c.7c, exploration seeding sec 12):
    anneal LINEARLY from ``tau_start`` (gen 0, more stochastic => broader exploration) to
    ``tau_end`` (held from gen ``anneal_gens`` on, the calibrated baseline => exploitation).
    ``anneal_gens <= 0`` (or equal endpoints) => constant ``tau_end`` (no anneal). The KL-to-BC
    anchor (3c.7a) makes the early high-tau exploration safe. **Whatever this returns is used
    for BOTH collection AND that generation's PPO log-prob recompute** (the 3c.7a tau-match
    invariant) — the caller drives both from this single value."""
    if anneal_gens <= 0 or tau_start == tau_end:
        return float(tau_end)
    frac = min(1.0, max(0.0, gen / float(anneal_gens)))     # 0 at gen0 -> 1 at anneal_gens
    return float(tau_start + (tau_end - tau_start) * frac)


def target_kl_for_generation(gen: int, base: Optional[float], relax_per_gen: float = 0.0,
                             cap: Optional[float] = None) -> Optional[float]:
    """KL-to-BC early-halt threshold for generation ``gen`` (sec 12). The KL anchor stays
    STATIC at gen-0 BC, so as a genuinely-stronger champion drifts further from the human
    prior its KL-to-BC grows; a FIXED threshold would eventually halt good generations. This
    relaxes the bar LINEARLY: ``base + relax_per_gen*gen`` (optionally capped). The default
    ``relax_per_gen=0`` returns ``base`` unchanged — no behaviour change unless opted into.
    ``base is None`` (guard off) stays None. The relaxed bar still rises SLOWLY, so a sudden
    collapse spike in KL-to-BC stays above it and still halts."""
    if base is None:
        return None
    t = float(base) + max(0.0, float(relax_per_gen)) * max(0, int(gen))
    return min(t, float(cap)) if cap is not None else t


def resolve_eval_battles(eval_battles, n_eval_teams: int) -> int:
    """Auto-size the gauntlet eval budget when unset (task 3c.7b). ``None`` => 2x the ordered
    team-pairs, i.e. FULL both-orientation side-balanced coverage with each matchup sampled
    ~twice (so the promotion-gate read isn't matchup-luck; sec 15/16). An explicit int passes
    through unchanged (use a small one, e.g. 12, for fast UI smokes)."""
    if eval_battles is not None:
        return int(eval_battles)
    pairs = max(1, n_eval_teams * (n_eval_teams - 1))
    return 2 * pairs


def server_recycle_index(done: int, restart_server_every: int, n_servers: int):
    """Which pool-server INDEX to recycle at gen boundary ``done`` — or ``None`` to recycle nothing
    this gen (22f staggered anti-bloat). Refresh ONE server every ``restart_server_every // K`` gens,
    round-robin, so each is recycled every ``restart_server_every`` gens but they never all go down
    together (which would stall the whole run). ``K=1`` reduces to "recycle the single server every
    ``restart_server_every`` gens"; ``restart_server_every=0`` disables recycling. Pure → unit-tested."""
    if not restart_server_every or done <= 0:
        return None
    k = max(1, int(n_servers))
    stride = max(1, int(restart_server_every) // k)
    if done % stride != 0:
        return None
    return (done // stride - 1) % k


def split_clone_pins(league_clones) -> Tuple[List[str], Dict[str, Tuple[str, ...]]]:
    """``--league-clones`` items are ``CKPT`` or ``CKPT@TEAM[+TEAM…]`` (2026-10-05, general-strength B4: the
    exploiters' frozen target plays ONLY the served team). Returns the checkpoint paths (in order) and the pins
    ``{path: (team, …)}``."""
    paths: List[str] = []
    pins: Dict[str, Tuple[str, ...]] = {}
    for item in league_clones or ():
        p, sep, teams = str(item).partition("@")
        paths.append(p)
        if sep:
            t = tuple(x for x in teams.split("+") if x.strip())
            if not t:
                raise ValueError(f"--league-clones {item!r}: '@' needs at least one team name")
            pins[p] = t
    return paths, pins


def apply_learner_damage_calc(ac, damage_calc: Optional[bool], *, resumed: bool = False,
                              probe: Optional[Callable[[], Optional[str]]] = None) -> bool:
    """2026-10-05 B5a (general-strength plan): the LEARNER's damage numbers. ``--damage-calc`` / ``--no-damage-calc``
    set them; without the flag the learner keeps what its start checkpoint was trained on (a resume: what the
    snapshot recorded). Every saved generation is stamped with it (``ActorCritic.state_checkpoint``), so the run's
    snapshots, the re-test and serving encode it the same way; frozen opponents keep their own (their checkpoint's
    stamp / marker). ON needs a WORKING calculator — else the run would train on the hand-written numbers while
    believing otherwise — so ``probe`` (default: ask the sidecar one question; returns the version or None) must
    answer, or the launch stops (exit 2). Returns the learner's setting."""
    from v_dance.play import model_io as _MIO
    before = _MIO.model_uses_calc(ac.policy)
    if damage_calc is not None:
        if resumed and bool(damage_calc) != before:
            print(f"[resume] ⚠ --{'' if damage_calc else 'no-'}damage-calc CHANGES the learner's damage numbers "
                  f"mid-run ({'calculator' if before else 'hand-written'} → "
                  f"{'calculator' if damage_calc else 'hand-written'})", file=sys.stderr)
        ac.policy._damage_calc = bool(damage_calc)
    on = _MIO.model_uses_calc(ac.policy)
    if not on:
        print("   damage numbers (B5a): the learner uses the HAND-WRITTEN numbers"
              + (" (its start checkpoint's)" if damage_calc is None else " (--no-damage-calc)"))
        return False
    version = (probe or _probe_damage_calc)()
    if not version:
        print("[gen] FATAL: the learner is set to the official damage calculator but it does not answer here "
              "(Node + tools/damage_calc: `npm ci`; VD_DAMAGE_CALC=0 disables it) — refusing to train on the "
              "hand-written numbers by accident", file=sys.stderr)
        sys.exit(2)
    print(f"   DAMAGE NUMBERS (B5a): the learner uses the OFFICIAL CALCULATOR (@smogon/calc {version})"
          + (" (--damage-calc)" if damage_calc else " (its start checkpoint's)")
          + "; every frozen opponent keeps the numbers it was trained on; a 'damage calc:' line per generation")
    return True


def _probe_damage_calc() -> Optional[str]:
    """The calculator's version when it answers one known question in this process, else None."""
    try:
        from v_dance.encoders.damage_calc import get_damage_calc
        c = get_damage_calc()
        if c is None:
            return None
        r = c.query([{"a": {"species": "tyranitar"}, "d": {"species": "rillaboom"}, "move": "rockslide"}])
        return c.version if r and r[0] is not None else None
    except Exception:
        log.warning("damage-calculator probe failed", exc_info=True)
        return None


def run_live_generations(ckpt, *, n_generations=None, team_pool, team_chooser,
                         archive_dir, eval_team_pool=None,
                         gen_cfg: GenConfig = GenConfig(), ppo_cfg=None,
                         train_cfg=None, tau_start: float = 1.3, tau_end: float = 1.0,
                         tau_anneal_gens: int = 12, seed: int = 0,
                         eval_battles=None, mirror_battles: int = 360, manage_server: bool = True,
                         device: str = "cpu", n_workers: int = 1, collect_workers=None,
                         collect_procs: int = 1, collect_async_per_proc: int = 3,
                         resume_from=None, resume_gen=None, keep_snapshots: int = 25,
                         save_replays: bool = False, keep_replay_buffers: int = 200,
                         restart_server_every: int = 20, n_servers: int = 1,
                         snapshot_path=None, max_hours=None, spawn_rooms: int = 0,
                         own_team=None, own_mirror_frac: float = 0.2, opp_weights=None,
                         league_clones=(), clone_frac: float = 0.0,
                         stop_after_stale: int = 0, cover_kinds: bool = False,
                         clone_own_teams: bool = True, panel=None, panel_battles: int = 100,
                         panel_patience: int = 5, panel_team_pool=None,
                         register_arms: bool = False,
                         register_prefix: str = "era5b_g",
                         bandit_config=None, drill=None,
                         learner_tp=None, tp_learn: bool = False, tp_cfg=None,
                         mega_hold=None, reward_v2: bool = False,
                         damage_calc: Optional[bool] = None,
                         heldout=None, heldout_battles: int = 100, heldout_pins=None) -> dict:
    """Run real generations end-to-end (collect via the league -> PPO update -> gauntlet
    eval -> promotion gate -> admit/refresh/revert), RESUMABLY (3c.4 / #20): a PER-GENERATION
    snapshot (``snap_gen{N}.pt`` in ``archive/sub_checkpoints/``) is written after every generation, so a later run
    can ``resume_gen`` from ANY kept generation (an int N continues at N+1; ``"latest"`` = the
    newest; ``None`` = fresh from ``--ckpt``). ``resume_from`` is the legacy explicit-file path.
    ``keep_snapshots`` bounds how many per-gen snapshots are retained (0 = all). The run stops
    cleanly on Ctrl-C or after ``max_hours``; ``n_generations=None`` => run until stopped. The
    Showdown server is started ONCE and reused across collect + eval.

    ``team_pool`` is the TRAINING pool (sec 15: draw both sides from the full archetype-rich
    set for pilot/counter exposure); ``eval_team_pool`` (default = ``team_pool``) is the
    CONTROLLED, side-balanced set the gauntlet gate judges on — so a generation's measured
    strength isn't 'got lucky with the team draw' (sec 15).

    W2 (2026-09-03, docs/w2_era5b_run_design_2026-09-03.md): ``own_team`` puts THAT team on the
    model seat in every collection AND eval game (opponent seat still general, ``own_mirror_frac``
    mirrors, ``opp_weights`` usage-weighted); ``register_arms`` hands every PROMOTED generation to
    the serve-side bandit as an argmax arm so the LADDER judges it."""
    import asyncio
    import time as _time

    import v_dance.play.run_local_battle as R
    from v_dance.encoders import calc_bridge as _CB
    from v_dance.rl.actor_critic import ActorCritic
    from v_dance.rl.trainer import PPOTrainer
    from v_dance.selfplay import mp_collect as MP
    from v_dance.selfplay import resume as RS
    from v_dance.selfplay.status import LiveStatus

    archive = Path(archive_dir)
    archive.mkdir(parents=True, exist_ok=True)
    # #18b spectate: a per-RUN folder live/<start-stamp>/gen_<N>/{replays,eval}. In-flight battles
    # write there; on finish they're SAVED (save_replays) or deleted. Each run = a fresh folder, so
    # no clearing needed; the dashboard recursively globs live/ for the currently-live battles.
    from v_dance.selfplay.status import run_stamp as _run_stamp, gen_kind_dir as _gen_kind_dir
    live_run_dir = archive / "live" / _run_stamp()
    print(f"   spectate: live/{live_run_dir.name}/gen_*/<replays|eval>  "
          f"({'SAVING .html replays' if save_replays else 'live-only (deleted on finish)'})")
    _eval_pool = list(eval_team_pool) if eval_team_pool else list(team_pool)
    _eval_pairs = len(_eval_pool) * (len(_eval_pool) - 1)
    eval_battles = resolve_eval_battles(eval_battles, len(_eval_pool))
    # 3c.8c: collection is latency-bound (light CPU) so it can run MORE concurrent battles
    # than the cap-derived `n_workers`; eval is heavier (fast scripted battles) so it stays at
    # n_workers. collect_workers defaults to n_workers (no change unless the user opts in).
    cw = max(1, int(collect_workers)) if collect_workers else n_workers
    # 14b.3: collect_procs > 1 → TRUE multiprocessing collection (bypasses the GIL on the per-turn
    # model inference; probe 14a ~5x). The pool object is cheap — workers spawn lazily on the first
    # submit, after the server is up — and is torn down in the finally. procs=1 keeps the asyncio
    # path verbatim (zero behaviour change).
    _mp = bool(collect_procs and int(collect_procs) > 1)
    if heldout and not _mp:                            # 2026-10-05 B5b: so does the held-out panel
        print("[gen] FATAL: --heldout-panel needs --collect-procs >= 2", file=sys.stderr)
        sys.exit(2)
    if panel and not _mp:                              # the panel rides the multiprocess eval batch
        print("[gen] FATAL: --panel needs --collect-procs >= 2 (its games run in parallel on the worker "
              "pool; the single-process path has no panel)", file=sys.stderr)
        sys.exit(2)
    if drill is not None and not _mp:                  # 2026-10-02 drills ride the multiprocess collection
        print("[gen] FATAL: --drill needs --collect-procs >= 2 (the drill's pressure + scoreboard live in the "
              "multiprocess collector)", file=sys.stderr)
        sys.exit(2)
    if learner_tp and not _mp:                         # 2026-10-03 the picker rides the multiprocess collector
        print("[gen] FATAL: --learner-tp needs --collect-procs >= 2 (the learner's picker + its decision "
              "records live in the multiprocess collector)", file=sys.stderr)
        sys.exit(2)
    if tp_learn and not learner_tp:
        print("[gen] FATAL: --tp-learn needs --learner-tp (the picker it trains)", file=sys.stderr)
        sys.exit(2)
    _mh_on = bool(mega_hold is not None and getattr(mega_hold, "on", False))
    if _mh_on and not _mp:                             # 2026-10-03 the mega-hold rides the multiprocess collector
        print("[gen] FATAL: --mega-hold-p / --mega-hold-p-weather need --collect-procs >= 2 (the exploration lives "
              "in the multiprocess collector's recording players)", file=sys.stderr)
        sys.exit(2)
    if _mh_on:
        print("   MEGA-HOLD exploration ON: " + mega_hold.describe())
    if reward_v2 and not _mp:                          # 2026-10-04 reward v2 rides the multiprocess collector
        print("[gen] FATAL: --reward-v2 needs --collect-procs >= 2 (the field potential + the loss margin are recorded "
              "by the multiprocess collector's recording players)", file=sys.stderr)
        sys.exit(2)
    rv2_stats: list = []                               # 2026-10-04 reward v2: the per-gen readout (κ, margin, field, guards)
    from v_dance.selfplay import mega_hold as MH
    mh_stats: list = []                                # per-gen hold games / forced steps / importance weights
    _drill_gen: dict = {}                              # gen -> (drill rows, pressure stats) from collect_fn
    pool = MP.CollectionPool(int(collect_procs)) if _mp else None
    if _mp:
        MP.sweep_mp_ckpts(archive)   # reclaim any per-gen worker ckpts orphaned by a prior crash
        print(f"   collection: MULTIPROCESS {collect_procs} procs x {collect_async_per_proc} "
              f"battles each (~{int(collect_procs) * int(collect_async_per_proc)} concurrent, "
              f"~{round(int(collect_procs) * 0.6, 1)}GB RAM)")
    else:
        print(f"   workers: collect={cw}  eval={n_workers}")
    print(f"   teams: TRAIN pool={len(team_pool)} (archetype draw, sec 15)  "
          f"EVAL pool={len(_eval_pool)} ({_eval_pairs} pairs)  "
          f"eval-battles={eval_battles}/opp (~{3 * eval_battles} games/gen)")
    if 0 < eval_battles < _eval_pairs:
        print(f"   [eval] {eval_battles} battles/opp < {_eval_pairs} ordered team-pairs -> "
              f"PARTIAL (but seed-fixed, gen-over-gen reproducible) coverage. For full "
              f"both-orientation side-balancing use --eval-battles >= {_eval_pairs}.")

    # Build from the base ckpt (architecture + frozen-BC reference), THEN overlay the
    # resume snapshot's trained state if present (sec 17 — ref/arch re-derived, not stored).
    # 3c.8b: the actor-critic + optimisers live on `device` (cuda => GPU PPO update); collection
    # uses a CPU inference-copy (see collect_fn). Resume maps the snapshot onto `device` too.
    # Resolve the resume snapshot FIRST: a bad --resume-gen fails before the actor-critic is built.
    try:
        _resume_path = RS.resolve_resume(archive, resume_gen=resume_gen, explicit_path=resume_from)
    except (ValueError, TypeError):
        print(f"[resume] invalid --resume-gen {resume_gen!r} (use an int or 'latest')", file=sys.stderr)
        sys.exit(2)
    if _resume_path is not None and not Path(_resume_path).exists():
        avail = [g for g, _ in RS.list_snapshots(archive)]
        print(f"[resume] snapshot not found: {_resume_path}  (available generations: "
              f"{avail if avail else 'none'})", file=sys.stderr)
        sys.exit(2)

    ac = ActorCritic.from_bc_checkpoint(ckpt, device=device)
    trainer = PPOTrainer(ac, ppo_cfg, train_cfg, seed=seed, device=device)
    # Base KL-to-BC early-halt threshold (the relax schedule rises from this each gen; sec 12).
    _base_target_kl = trainer.tcfg.target_kl_from_bc
    league = OpponentLeague(latest_path=str(ckpt))
    history = GenerationHistory()
    if _resume_path is not None:
        league, history, _snap = RS.load_into(_resume_path, actor_critic=ac, trainer=trainer,
                                              device=device)
        print(f"[resume] loaded {Path(_resume_path).name} — continuing at generation "
              f"{history.generation} (league={len(league.snapshots)})")
        # 10-01: a snapshot can list league members whose checkpoint a LATER generation evicted (resume --resume-gen N
        # after the run went past N). Playing them = an opponent with no model that never moves ("NO model loaded")
        # → stalled chunks + junk PFSP. Drop them LOUDLY; champions are never evicted, so the gate target survives.
        # review F5 (10-02): the drill is rebuilt from the CLI only — say so when a resume changes it
        _prev_drill = next((r.drill.get("drill") for r in reversed(history.records)
                            if isinstance(getattr(r, "drill", None), dict) and r.drill.get("drill")), None)
        if _prev_drill and drill is None:
            print(f"[resume] ⚠ this run was a DRILL ({_prev_drill}); resumed WITHOUT --drill — from here it is a "
                  f"plain run (no drill pool, no pressure, no DRILL line)", file=sys.stderr)
        elif drill is not None and _prev_drill and _prev_drill != drill.drill.name:
            print(f"[resume] note: the drill changes {_prev_drill} -> {drill.drill.name}; the DRILL curve mixes the two")
        elif drill is not None and history.records and not _prev_drill:
            print(f"[resume] note: a plain run continues as DRILL {drill.drill.name} from here")
        _gone = league.drop_missing()
        if _gone:
            print(f"[resume] ⚠ dropped {len(_gone)} league member(s) whose checkpoint no longer exists: "
                  f"{', '.join(s.snapshot_id for s in _gone)} (league={len(league.snapshots)})")
    _learner_calc = apply_learner_damage_calc(ac, damage_calc, resumed=_resume_path is not None)
    calc_stats: list = []                              # 2026-10-05 B5a: per-gen damage-calculator counts (collection)
    # 2026-10-03 the TEAM PICKER IN THE LOOP (v_dance/selfplay/tp_learning.py): the learner picks with tp_state["path"]
    # + explores (Stage 1); with tp_learn the picker trains on each generation's results and is saved per gen as
    # <archive>/tp/tp_gen{N}.pt (Stage 2). The eval / panel play every candidate with ITS picker.
    from v_dance.selfplay import tp_learning as TPL
    _tp_cfg = tp_cfg or TPL.TPLearnConfig()
    tp_state = {"path": str(learner_tp) if learner_tp else None, "learner": None, "stats": []}
    if learner_tp:
        if _resume_path is not None and history.generation > 0:
            _prev_tp = TPL.tp_path_for(archive, history.generation - 1)
            if _prev_tp.exists():
                tp_state["path"] = str(_prev_tp)
                print(f"[resume] picker: {_prev_tp.relative_to(archive).as_posix()} (the resumed generation's pair)")
            elif tp_learn:
                print(f"[resume] ⚠ no {_prev_tp.name} — the picker restarts from --learner-tp {learner_tp}",
                      file=sys.stderr)
        if tp_learn:
            _resumed_tp = tp_state["path"] != str(learner_tp)
            tp_state["learner"] = TPL.TPLearner(tp_state["path"],
                                                anchor_path=TPL.anchor_of(tp_state["path"]) or str(learner_tp),
                                                cfg=_tp_cfg,
                                                opt_state_path=(TPL.opt_path_for(tp_state["path"])
                                                                if _resumed_tp else None))
            if _resumed_tp:
                print("[resume] picker optimizer: " + ("Adam state + shuffle RNG RESTORED"
                                                       if tp_state["learner"].opt_restored
                                                       else "no saved state — a fresh Adam"))
        print(f"   TEAM PICKER IN THE LOOP (10-03): the learner picks with {tp_state['path']} "
              f"(explore tau={_tp_cfg.tau} eps={_tp_cfg.eps}); "
              + (f"LEARNING ON (lr={_tp_cfg.lr} epochs={_tp_cfg.epochs} kl={_tp_cfg.kl_coef} "
                 f"ent={_tp_cfg.ent_coef}; anchor = {tp_state['learner'].anchor_path}) → <archive>/tp/tp_genN.pt"
                 if tp_state["learner"] is not None else "learning OFF (Stage 1: the picker is fixed)")
              + "; eval + panel play each candidate with its picker")
    # 2026-10-04 REWARD v2 (v_dance/rl/reward.py): the fade spans gens 0 .. (where this launch ends) — a resume continues
    # the original schedule when --generations = the generations left
    _rv2_total = (int(history.generation) + int(n_generations)) if n_generations else None   # gens 0 .. total-1
    if reward_v2:
        from v_dance.rl import reward as _RW
        _end = (_rv2_total - 1) if _rv2_total else None
        _full = [g for g in range(0, (_end or 0) + 1) if _RW.field_fade(g, _rv2_total) >= 1.0]
        print(f"   REWARD v2 ON (10-04): a win +1 · a loss -1 + {_RW.LOSS_MARGIN:g} × (their brought mons fainted)/"
              f"{_RW.BRING} · a draw 0 · field potential {_RW.FIELD_STRENGTH:g} per side (weather + terrain, ownership "
              f"= who can set it) paid as γΦ(s') − Φ(s) on battle-net steps · every reward × {_RW.V2_SCALE:.4f} · "
              + (f"field credit full strength through gen {max(_full)}, linear to 0 at gen {_end}"
                 if _end is not None and _full else "field credit NEVER fades (open-ended run)")
              + " · the picker gets the same terminal value, no field credit")
    if league_clones:                                  # league P1 (2026-09-30): behaviour-cloned human opponents
        _paths, _pins = split_clone_pins(league_clones)
        league.clones = tuple(_paths)
        league.cfg.clone_frac = float(clone_frac)
        print(f"[league] {len(league.clones)} clone opponent(s) at {league.cfg.clone_frac:.0%} of games")
        league.clone_teams = {}
        if clone_own_teams:                            # an archetype clone plays ITS archetype's pool teams
            from v_dance.selfplay.build_clone import clone_archetype, clone_team_map
            league.clone_teams = {k: tuple(v) for k, v in clone_team_map(league.clones, team_pool).items()
                                  if k not in _pins}
            for c in league.clones:
                if c in _pins:
                    continue
                a, n = clone_archetype(c), len(league.clone_teams.get(c, ()))
                print(f"[league]   {Path(c).parent.name}: "
                      + (f"archetype {a} -> {n} pool team(s)" if n else
                         "no archetype -> the pairing's team" if a is None else
                         f"archetype {a} -> NO pool team of its own, uses the pairing's team"))
        if _pins:                                      # 2026-10-05 B4: a PINNED clone (CKPT@TEAM[+TEAM]) plays only these
            import v_dance.play.run_local_battle as _RLB
            for c, teams in _pins.items():
                for t in teams:
                    _RLB.resolve_team_path(t)          # a typo'd team exits HERE, not hours into the run
                league.clone_teams[c] = tuple(teams)
                from v_dance.selfplay.tp_learning import paired_tp_for as _ptp
                _tp = _ptp(c)
                print(f"[league]   {Path(c).parent.name}: PINNED to {' + '.join(teams)} · picker "
                      + (f"its own pair {Path(_tp).parent.name}/{Path(_tp).name}" if _tp else "the shared one"))
    league.cover_kinds = bool(cover_kinds)             # preflight: rotate through every opponent
    stop = RS.StopController(max_hours=max_hours)
    status = LiveStatus(archive / "status.json", min_interval=0.5)   # live feed; throttled (3c.8c)
    status.start_run(n_generations, hours=max_hours)

    thru = {"games": 0, "secs": 0.0}     # 3c.8a throughput measurement (sec 20: measure first)

    def collect_fn(ac_, lg, gen):
        # 3c.7c: one tau drives BOTH collection AND this gen's PPO recompute (3c.7a invariant).
        tau_gen = tau_for_generation(gen, tau_start, tau_end, tau_anneal_gens)
        trainer.cfg.tau = tau_gen
        # sec 12: relax this gen's KL-to-BC early-halt bar from its base (static BC anchor's
        # KL grows as a stronger champion drifts; default relax=0 → unchanged).
        trainer.tcfg.target_kl_from_bc = target_kl_for_generation(
            gen, _base_target_kl, trainer.tcfg.target_kl_relax_per_gen, trainer.tcfg.target_kl_max)
        if reward_v2:                                  # 2026-10-04: this gen's field-potential strength (the fade)
            from v_dance.rl.reward import field_fade as _fade
            trainer.field_kappa = _fade(gen, _rv2_total)
        # 3c.8b: collection runs on CPU (sec 20) — use a CPU inference-copy when the trainer
        # lives on the GPU; the copy reflects the latest trained weights (remade each gen).
        status.phase("collecting", generation=gen, games_total=gen_cfg.n_games)
        if tau_anneal_gens > 0 and tau_start != tau_end:
            print(f"   collect: tau={tau_gen:.3f} (gen {gen}; anneal {tau_start}->{tau_end} "
                  f"over {tau_anneal_gens} gens)")
        t0 = _time.perf_counter()
        if pool is not None:
            # 14b.3: multiprocess collection — freeze the current weights to a per-gen ckpt the
            # workers reload, fan the chunks across processes, fold results + apply PFSP in main.
            # STOP SEMANTICS: a stop (Ctrl-C / --hours) is honoured at GEN BOUNDARIES — the current
            # gen's batch runs to completion (bounded by mp throughput, ~tens of seconds), then the
            # loop exits. The finer per-chunk drain is the asyncio path's (stop_check → run_jobs).
            _ckpt = MP.mp_ckpt_path(archive, gen)
            _coll_live = _gen_kind_dir(live_run_dir, gen, "replays")
            _merged: dict = {}                         # 2026-10-05 B5a: calc counts + per-opponent W/L of this batch
            try:
                trajs, src = MP.collect_with_pool(
                    ac_, lg, gen_cfg.n_games, team_pool=team_pool, ckpt_path=_ckpt,
                    submit_fn=pool.submit,
                    save_ckpt_fn=lambda a, p, _g=gen: MP.save_inference_ckpt(a, p, generation=_g),
                    n_procs=int(collect_procs), async_per_proc=int(collect_async_per_proc),
                    tau=tau_gen, seed=seed + gen * 1000, matchup_seed=gen,
                    team_chooser=team_chooser, status=status, live_dir=_coll_live,
                    save_replays=save_replays, generation=gen,   # 22d: gen-keyed account names
                    ports=_pool_ports,                           # 22f: spread workers across the pool
                    spawn_rooms=_spawn,                          # W2: server-side spawner per pair
                    own_team=own_team, own_mirror_frac=own_mirror_frac,
                    opp_weights=opp_weights,                     # W2: own seat every game
                    # 2026-10-02 drills: opponent pressure (snapshot/clone only) + the logs for the scoreboard
                    pressure=(drill.pressure if drill is not None else None),
                    pressure_bias=(drill.bias if drill is not None else 0.0),
                    score=drill is not None,
                    opp_draw=("multinomial" if drill is not None else "largest_remainder"),
                    drill_sink=((lambda rows, ps, _g=gen: _drill_gen.__setitem__(_g, (rows, ps)))
                                if drill is not None else None),
                    # 2026-10-03 picker in the loop (None = the first-4 heuristic, byte-identical)
                    learner_tp=tp_state["path"], learner_tp_tau=_tp_cfg.tau, learner_tp_eps=_tp_cfg.eps,
                    # 2026-10-03 mega-hold exploration (None = off, byte-identical)
                    mega_hold=(mega_hold.to_spec() if _mh_on else None),
                    reward_v2=bool(reward_v2),                   # 2026-10-04 (False = v1, byte-identical)
                    result_sink=lambda m: _merged.__setitem__("m", m))
                _calc_gen = dict(getattr(_merged.get("m"), "calc_stats", None) or {})
                _wl_gen = dict(getattr(_merged.get("m"), "opp_wl", None) or {})
            finally:
                # ALWAYS drop the per-gen ckpt — even if collection raised (Ctrl-C lands inside the
                # blocking submit) — else a full-weight file orphans each crashed gen (review fix).
                try:
                    Path(_ckpt).unlink(missing_ok=True)
                except Exception:
                    pass
        else:
            coll_ac = ac_.inference_copy("cpu") if device != "cpu" else ac_
            _calc0 = _CB.snapshot()                    # B5a: this process encodes every game here
            trajs, src = asyncio.run(collect_with_league(
                coll_ac, lg, gen_cfg.n_games, team_pool=team_pool, tau=tau_gen,
                seed=seed + gen * 1000, matchup_seed=gen, team_chooser=team_chooser,
                n_workers=cw, stop_check=stop.should_stop, status=status,
                live_dir=_gen_kind_dir(live_run_dir, gen, "replays"), save_replays=save_replays,
                own_team=own_team, own_mirror_frac=own_mirror_frac, opp_weights=opp_weights,
                name_salt=str(gen)))   # 22d: gen-keyed account names
            _calc_gen, _wl_gen = _CB.since(_calc0), {}
        dt = _time.perf_counter() - t0
        thru["games"] += gen_cfg.n_games
        thru["secs"] += dt
        gpm = gen_cfg.n_games / dt * 60.0 if dt > 0 else float("nan")
        avg = thru["games"] / thru["secs"] * 60.0 if thru["secs"] > 0 else float("nan")
        # sec 20 throughput readout: games/min this gen + running avg (sizes generations to
        # wall-clock; the measurement that gates the 3c.8b/c optimisations).
        print(f"   throughput: {gen_cfg.n_games} games in {dt:.1f}s = {gpm:.1f} games/min "
              f"(avg {avg:.1f}/min, {len(trajs)} trajs)")
        # 2026-10-05 B5a: the damage calculator's health over this collection + our W/L per opponent
        calc_stats.append({"generation": gen, **_calc_gen})
        _cl = _CB.summary(_calc_gen)
        if _cl:
            print("        " + _cl)
        if _learner_calc and (int(_calc_gen.get("encodes_unavailable", 0)) > 0 or _CB.kept_share(_calc_gen) > 0.01
                              or not _cl):
            print(f"        ⚠ DAMAGE CALCULATOR UNHEALTHY this generation (the learner is set to it): "
                  f"{_cl or 'no calculator encode was counted'} — bands that kept the hand-written value trained "
                  f"the learner on the OLD numbers", file=sys.stderr)
        _wll = MP.opp_wl_line(_wl_gen)
        if _wll:
            print("        " + _wll)
        if _mh_on:                                     # 2026-10-03 the mega-hold exploration's readout
            _mhs = {"generation": gen, **MH.summarize_trajectories(trajs)}
            mh_stats.append(_mhs)
            print("        " + MH.format_stats(_mhs))
        if reward_v2:                                  # 2026-10-04 the reward-v2 readout (logged-only guards)
            from v_dance.selfplay import field_shaping as _FS
            _rvs = {"generation": gen, **_FS.summarize_trajectories(trajs, trainer.field_kappa)}
            rv2_stats.append(_rvs)
            print("        " + _FS.format_stats(_rvs))
            try:
                import json as _json
                with open(archive / "reward_v2_stats.jsonl", "a", encoding="utf-8") as _f:
                    _f.write(_json.dumps(_rvs) + "\n")
            except OSError:
                pass
        if tp_state["learner"] is not None:           # 2026-10-03 Stage 2: the picker learns from these games
            _t1 = _time.perf_counter()
            _st = tp_state["learner"].update(TPL.training_records(trajs))   # fallback games + twins dropped
            _st["opt_restored"] = bool(tp_state["learner"].opt_restored)
            # ALWAYS write this gen's file (a skipped update saves the unchanged weights) so the eval, the
            # panel-pass copy and a later --resume-gen always find tp_gen{N}.pt
            tp_state["path"] = tp_state["learner"].save(TPL.tp_path_for(archive, gen), gen)
            _st["secs"] = round(_time.perf_counter() - _t1, 1)
            tp_state["stats"].append({"generation": gen, **_st})
            TPL.append_stats(archive, gen, _st)
            print("        " + TPL.summarize(_st) + f" [{_st['secs']}s]")
        elif tp_state["path"]:                         # Stage 1 only: the picker drives, nothing learns
            _n_tp = sum(1 for t in trajs if getattr(getattr(t, "meta", None), "tp_learn", None))
            print(f"        picker in the loop: {_n_tp}/{len(trajs)} trajectories carry a picker decision "
                  f"(learning OFF)")
        return trajs, src

    def save_fn(ac_, gen):
        # Per-gen policy checkpoints live in <archive>/checkpoints/ (tidy archive; the full-state
        # resume snapshots go in <archive>/sub_checkpoints/). The league/gate store + reload THIS
        # returned path, so moving the dir needs no other change.
        ckpt_dir = archive / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        p = ckpt_dir / f"gen{gen}.pt"
        ac_.save(p, generation=gen)
        if tp_state["path"]:                         # 2026-10-03: this checkpoint's picker (verified sidecar)
            TPL.record_pair(p, tp_state["path"])
        return str(p)

    def eval_fn(path, prev_best_path=None):
        t0 = _time.perf_counter()
        # The eval matchup seed varies per generation (keyed to the gen) so the fixed 6-team pool
        # isn't a static target a champion-exploiter overfits — deterministic/resumable, averaging
        # the fixed-pool matchup luck out across gens (red-team finding).
        _eval_live = _gen_kind_dir(live_run_dir, history.generation, "eval")   # #18b: eval spectate dir
        if pool is not None:
            # #19: multiprocess EVAL on the SAME pool — fan the gauntlet descriptors across the
            # collection worker processes (the GIL win applied to eval). model_elo stays in main.
            from v_dance.selfplay import mp_eval as ME
            import v_dance.eval.gauntlet as GA
            opps = list(SCRIPTED_OPPONENTS) + (["prev_best"] if prev_best_path else [])
            results, _src = ME.eval_with_pool(
                path, opponents=opps, team_pool=_eval_pool, battles_per_opponent=eval_battles,
                team_chooser=team_chooser, submit_fn=pool.submit, prev_best=prev_best_path,
                mirror_battles=mirror_battles, matchup_seed=seed + history.generation,
                n_procs=int(collect_procs), async_per_proc=int(collect_async_per_proc),
                live_dir=_eval_live, save_replays=save_replays,
                generation=history.generation,   # 22d: gen-keyed account names
                ports=_pool_ports,               # 22f: spread eval workers across the pool
                own_team=own_team,               # W2: own seat vs the eval pool, mirror own-vs-own
                panel=panel, panel_battles=panel_battles,   # 10-01: the fixed PANEL, same parallel batch
                panel_team_pool=panel_team_pool,
                candidate_team_chooser=tp_state["path"],  # 2026-10-03: the pair (None = the shared picker)
                # 2026-10-05 B5b: the HELD-OUT panel — the candidate on its own team (the ladder shape), pinned
                # opponents on theirs; every opponent with its own picker + damage numbers
                heldout=heldout, heldout_battles=heldout_battles, heldout_own_team=own_team,
                heldout_pins=heldout_pins)
            out = (results, GA.model_elo(results))
            _eval_label = f"{int(collect_procs)} procs"
        else:
            out = gauntlet_eval(path, teams=_eval_pool, team_chooser=team_chooser,
                                battles=eval_battles, manage_server=False, n_workers=n_workers,
                                prev_best_path=prev_best_path, mirror_battles=mirror_battles,
                                matchup_seed=seed + history.generation, stop_check=stop.should_stop,
                                live_dir=_eval_live, save_replays=save_replays,
                                own_team=own_team,                  # W2: own seat on the ladder
                                name_salt=str(history.generation))   # 22d: gen-keyed account names
            _eval_label = f"{n_workers} workers"
        dt = _time.perf_counter() - t0
        n_eval = sum(g for _w, g in out[0].values())     # total finished eval battles
        gpm = n_eval / dt * 60.0 if dt > 0 else float("nan")
        pb = out[0].get("prev_best")
        pb_s = f" | prev_best {pb[0]}/{pb[1]}" if pb else ""
        print(f"   eval throughput: {n_eval} games in {dt:.1f}s = {gpm:.1f} games/min "
              f"({_eval_label}){pb_s}")
        return out

    def hof_run(candidate_path, suspects):
        # Phase-2 HoF: play the candidate vs its past-champion suspects (server already up). Sync
        # wrapper (like collect_fn/eval_fn) so run_generation stays sync + offline-injectable.
        if not suspects:
            return []
        t0 = _time.perf_counter()
        out = asyncio.run(hof_eval(
            candidate_path, suspects, team_pool=_eval_pool, team_chooser=team_chooser,
            games_per_snapshot=gen_cfg.hof.games_per_snapshot, n_workers=n_workers,
            manage_server=False, matchup_seed=seed + history.generation,
            # task E: HoF past-champion battles spectate + save to eval/league/ too
            live_dir=_gen_kind_dir(live_run_dir, history.generation, "eval"),
            save_replays=save_replays, own_team=own_team,
            # 2026-10-03 picker in the loop: the PAIR (None = the shared picker, byte-identical)
            **({"candidate_team_chooser": tp_state["path"]} if tp_state["path"] else {})))
        dt = _time.perf_counter() - t0
        n = sum(g for _i, _w, g in out)
        print(f"   HoF eval: {len(out)} past champions, {n} games in {dt:.1f}s")
        return out

    def keep_fn(candidate_path, gen):
        # 10-01: a panel-passing generation is copied OUT of the evictable league into panel_pass/ (never pruned)
        import shutil as _sh
        dst = archive / "panel_pass" / f"gen{gen}.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        _sh.copy2(candidate_path, dst)
        print(f"        PANEL PASS -> kept a copy: {dst.relative_to(archive).as_posix()} (never evicted)")
        if tp_state["path"] and Path(tp_state["path"]).exists():   # 2026-10-03: and ITS picker (the pair)
            _tdst = archive / "panel_pass" / f"tp_gen{gen}.pt"
            _sh.copy2(tp_state["path"], _tdst)
            TPL.record_pair(dst, _tdst)
            print(f"        PANEL PASS -> its picker: {_tdst.relative_to(archive).as_posix()}")

    def heldout_fn(candidate_path, gen):
        # 2026-10-05 B5b: a generation in the held-out TOP 3 is copied out of the evictable league into heldout_top/
        # (never pruned; the re-test reads it), with its picker; one that later drops out of the top 3 stays
        import shutil as _sh
        dst = archive / "heldout_top" / f"gen{gen}.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        _sh.copy2(candidate_path, dst)
        _tdst = None
        if tp_state["path"] and Path(tp_state["path"]).exists():
            _tdst = archive / "heldout_top" / f"tp_gen{gen}.pt"
            _sh.copy2(tp_state["path"], _tdst)
            TPL.record_pair(dst, _tdst)
        print(f"        HELD-OUT TOP 3 -> kept {dst.relative_to(archive).as_posix()}"
              + (" + its picker" if _tdst else ""))

    def restore_fn(ac_, path):
        ac_.restore_from(path)        # reload champion policy + critic (collapse recovery)
        trainer.reset_optimizers()    # clear the stale Adam moments that drove the collapse,
                                      # so the next update doesn't re-shove the restored policy
        if tp_state["path"]:           # 2026-10-03 review F: and the champion's PICKER (the pair)
            _ptp = TPL.picker_after_restore(path, base_ckpt=ckpt, learner_tp=learner_tp)
            if _ptp is None:
                print(f"        revert: no recorded picker for {Path(path).name} — keeping {tp_state['path']}")
            else:
                tp_state["path"] = _ptp
                if tp_state["learner"] is not None:
                    _anc = tp_state["learner"].anchor_path
                    _fresh = _ptp == str(learner_tp)
                    tp_state["learner"] = TPL.TPLearner(_ptp, anchor_path=_anc, cfg=_tp_cfg,
                                                        opt_state_path=(None if _fresh else TPL.opt_path_for(_ptp)))
                print(f"        revert: the picker follows the champion -> {Path(_ptp).name}")

    def cleanup_fn(evicted):
        # Delete the checkpoint files of league snapshots that eviction dropped (sec 16) so the
        # archive doesn't grow without bound. Only OUR archived gen files, never a champion (those
        # aren't in `evicted`) or the base ckpt — and only after prune + before the resume save,
        # so nothing still references them.
        # only delete OUR archived gen files — the archive root (legacy flat layout) or the new
        # checkpoints/ sub-dir — never a champion, the base ckpt, or anything outside the archive.
        allowed = {archive.resolve(), (archive / "checkpoints").resolve()}
        for s in evicted:
            try:
                fp = Path(s.path)
                if fp.exists() and fp.parent.resolve() in allowed:
                    fp.unlink()
            except Exception:
                log.debug("evicted-snapshot file cleanup failed (non-fatal)", exc_info=True)

    def _save():
        # Per-gen snapshot named by the LAST COMPLETED generation (history.generation-1), so a
        # later run can --resume-gen any kept generation (task #20). Nothing to save until a gen
        # has completed (an interrupted gen 0 just restarts fresh). Prune to bound disk (~21MB ea).
        completed = history.generation - 1
        if completed < 0:
            return
        RS.save_snapshot(RS.snapshot_path_for(archive, completed), actor_critic=ac, trainer=trainer,
                         league=league, history=history, ppo_cfg=trainer.cfg, train_cfg=trainer.tcfg,
                         gen_cfg=gen_cfg, seed=seed)
        if not keep_snapshots or keep_snapshots <= 0:
            # 0 / None = retain EVERY per-gen snapshot so any generation can be resumed (--resume-gen N).
            print(f"   snapshots: keeping ALL (keep_snapshots={keep_snapshots}) — "
                  f"{len(RS.list_snapshots(archive))} on disk; resume any with --resume-gen N")
        else:
            RS.prune_snapshots(archive, keep_snapshots)

    # 22f: a POOL of K Showdown servers (ports 8000..8000+K-1). Spreading the worker processes
    # across them keeps any single server from saturating under concurrency (#22) or bloating over a
    # long run (#22c) — each sees ~1/K the battles. K=1 (default) is the single shared server,
    # byte-identical to before. An externally-managed server (manage_server=False) is always single.
    _n_servers = max(1, int(n_servers)) if manage_server else 1
    # audit: only the MULTIPROCESS collect/eval paths spread players across the pool ports; the asyncio
    # (collect_procs<=1) path binds every player to the default localhost:8000. So a >1 pool there would
    # launch + recycle extra Node servers that never carry a battle (wasted RAM/CPU). Clamp to 1 + warn.
    if _n_servers > 1 and not _mp:
        print(f"   [server] --servers {_n_servers} has NO effect with --collect-procs<=1 (the asyncio "
              f"collect/eval paths only use localhost:8000) — using 1 server.")
        _n_servers = 1
    # W2 spawn path (2026-09-03): the server-side spawner drives each worker's pair (mp collection only —
    # the asyncio path keeps the challenge protocol). The plugin must be in the clone BEFORE the servers
    # start (the launcher's `node build` at start compiles it).
    _spawn = max(0, int(spawn_rooms or 0))
    if _spawn and not _mp:
        print(f"   [spawn] --spawn-rooms {_spawn} applies to MULTIPROCESS collection only "
              f"(--collect-procs > 1) — ignored on the asyncio path.")
        _spawn = 0
    if _spawn and manage_server:
        try:
            from v_dance.selfplay.spawn_plugin import install_rlspawn
            _ins = install_rlspawn()
            print(f"   [spawn] rlspawn plugin {'installed' if _ins['changed'] else 'current'}; each worker "
                  f"pair keeps {_spawn} rooms alive")
        except Exception as exc:
            print(f"   [spawn] rlspawn plugin install FAILED ({exc!r}) — the spawn path may not work")
    server_pool = R.ServerPool(_n_servers, manage=manage_server).start_all()
    _pool_ports = server_pool.ports if _n_servers > 1 else None   # None => poke-env's 8000 default
    reports = []
    done = 0
    # Cap the BC-era diagnostic replay buffer (one uid-keyed .jsonl per battle player, never read by
    # the RL training) so a long run can't fill the disk. Pruned at run start (clears prior bloat) +
    # each gen boundary (no battle is mid-write then). 0 = keep all.
    from v_dance.play.vgc_base import prune_replay_buffer as _prune_rb
    _rb_dir = _REPO_ROOT / "artifacts" / "replay_buffer"
    _prune_rb(_rb_dir, keep_replay_buffers)
    try:
        while (n_generations is None or done < n_generations) and not stop.should_stop():
            _prune_rb(_rb_dir, keep_replay_buffers)        # trim the previous gen's traces
            # #22c/22f anti-bloat: a Node Showdown server leaks over a long run (accumulated battle
            # rooms → slow handshakes, stale challenges, eval STALLS by ~gen 50 even at low
            # concurrency). Recycle servers at GEN BOUNDARIES (no battle in flight → the next gen's
            # players just reconnect to a fresh one). With a POOL we STAGGER (one server per recycle
            # event, round-robin) so they never all go down at once; K=1 reduces to the old behaviour.
            _idx = server_recycle_index(done, restart_server_every, _n_servers) if manage_server else None
            if _idx is not None:
                _port = server_pool.ports[_idx]
                print(f"   [server] recycling pool server :{_port} after {done} gens "
                      f"({_n_servers} server(s), staggered anti-bloat)")
                server_pool.recycle(_port)
            rep = run_generation(ac, trainer, league, history, collect_fn=collect_fn,
                                 eval_fn=eval_fn, save_fn=save_fn, restore_fn=restore_fn,
                                 cleanup_fn=cleanup_fn,
                                 hof_eval_fn=(hof_run if gen_cfg.hof.enabled else None),
                                 status=status, cfg=gen_cfg, keep_fn=(keep_fn if panel else None),
                                 heldout_fn=(heldout_fn if heldout else None))
            if drill is not None:                      # 2026-10-02: the drill scoreboard, scored in MAIN
                _rows, _ps = _drill_gen.pop(rep["generation"], ([], {}))
                try:
                    from v_dance.selfplay import drills as _DR
                    _sb = _DR.gen_scoreboard(drill, _rows, _ps)
                except Exception as exc:               # a scoreboard bug must never cost a generation
                    _sb = {"drill": getattr(getattr(drill, "drill", None), "name", "?"), "games": 0,
                           "error": repr(exc)}
                rep["drill"] = _sb
                if history.records:
                    history.records[-1].drill = _sb
            print_generation_report(rep)
            if rep.get("heldout"):                    # 2026-10-05 B5b: the score log the top-3 re-test reads
                try:
                    import json as _json
                    _hw, _hf = panel_pooled(rep["heldout"])
                    with open(archive / "heldout_scores.jsonl", "a", encoding="utf-8") as _f:
                        _f.write(_json.dumps({"generation": rep["generation"], "wins": _hw, "games": _hf,
                                              "per": {k: list(v) for k, v in rep["heldout"].items()}}) + "\n")
                except OSError:
                    pass
            if register_arms and rep.get("promoted"):
                # W2: hand the PROMOTED snapshot to the serve-side bandit as an argmax arm, so the
                # LADDER judges it after the next bot restart (the retire rule bounds a regression
                # at ~40 games). NEVER fatal - a config problem must not kill a 6-hour run.
                _gp = archive / "checkpoints" / f"gen{rep['generation']}.pt"
                try:
                    from v_dance.ladder.update import DEFAULT_BANDIT_CONFIG
                    _cfg = bandit_config or DEFAULT_BANDIT_CONFIG   # a SMOKE points elsewhere
                    _entry = register_promoted_gen(_cfg, battle_ckpt=_gp, generation=rep["generation"],
                                                   prefix=register_prefix, own_team=own_team, base_ckpt=ckpt)
                    print(f"        bandit: registered arm {_entry['name']} -> {_gp.name}"
                          + (f" + its picker {Path(_entry['tp_ckpt']).name}"
                             if _entry.get("tp_ckpt") not in (None, "default") else "")
                          + " (restart the bot to serve it)")
                except Exception as exc:
                    print(f"        bandit: arm registration SKIPPED ({exc})")
            _hof = rep.get("hof")                   # Phase-2 HoF breadth-veto readout (P2.4)
            if _hof and _hof.get("reason") != "thin_pool_skip":
                susp = "  ".join(f"{r['snapshot_id']}:{r['wins']}/{r['games']}"
                                 f"{'*' if r['vetoed'] else ''}" for r in _hof.get("suspects", []))
                tag = "OVERRIDDEN" if _hof.get("overridden") else str(_hof.get("reason", "")).upper()
                wu = _hof.get("worst_upper")
                print(f"        HoF[{tag}] vs past champions: {susp}  worst={_hof.get('worst_snapshot_id')}"
                      + (f" upper={wu:.2f}" if wu is not None else ""))
            elif _hof:
                print(f"        HoF: skipped ({_hof.get('eligible', 0)} past champions < min_pool "
                      f"{gen_cfg.hof.min_pool}) — too few promotions to cycle yet")
            _alert = operator_alert(history)        # unattended-run watchdog (sec 16)
            if _alert:
                print(f"        ⚠ {_alert}")
            # audit: prune() never evicts champion snapshots (anti-cycle memory), so their ~21MB per-gen
            # checkpoints accumulate on disk unbounded over a long run with no operator-visible warning.
            # Surface a throttled heads-up so a disk-bound operator can act (no auto-eviction — champions
            # are the rollback/HoF targets).
            _n_champ = sum(1 for s in league.snapshots if s.is_champion)
            if _n_champ and _n_champ % 25 == 0:
                print(f"        ⚠ disk: {_n_champ} champion checkpoints retained (~{_n_champ * 21}MB; never "
                      f"auto-evicted) — prune old archive/checkpoints/genN.pt manually if low on disk.")
            us = rep.get("update_stats", {}) or {}
            print(f"        update: loss={us.get('loss', float('nan')):+.4f} "
                  f"kl_to_bc={us.get('kl_to_bc', float('nan')):.3e} "
                  f"EV={us.get('explained_variance', float('nan')):+.3f} "
                  f"clip_frac={us.get('clip_fraction', float('nan')):.2f} "
                  f"halted={us.get('halted')}")
            _save()                          # per-generation heartbeat snapshot
            from v_dance.selfplay import archive as AR   # manifest (self-play) — dashboard data source
            AR.write_generation_artifacts(archive, history, league)
            print("        archive: manifest.json")
            status.phase("idle", generation=rep["generation"])
            reports.append(rep)
            done += 1
            _pwhy = panel_stop(history, panel_patience) if panel else None
            if _pwhy:
                print(f"\n  [stop] PANEL: {_pwhy} — ending the run (--panel-patience {panel_patience}; 0 = off)")
                break
            _why = plateau_stop(history, stop_after_stale)
            if _why:
                print(f"\n  [stop] {_why} — ending the run to save power "
                      f"(--stop-after-stale {stop_after_stale}; to keep going anyway: "
                      f"--resume-gen latest --stop-after-stale 0)")
                break
    finally:
        status.finish_run()
        _save()                              # final flush (also on Ctrl-C / exception)
        if pool is not None:
            pool.close()                     # tear down the collection worker processes
            MP.sweep_mp_ckpts(archive)       # reclaim any per-gen worker ckpt left by a crashed gen
        server_pool.stop_all()               # 22f: tree-kill every pool server
    _latest = RS.latest_snapshot(archive)
    print(f"\n  ran {done} generation(s); latest snapshot -> "
          f"{_latest.name if _latest else '(none)'}  (resume with --resume-gen latest)")
    print(f"  Elo curve: {[(g, round(e) if e else None) for g, e in history.elo_curve()]}")
    print(f"  league   : {[s.snapshot_id for s in league.snapshots]}")
    _bp = best_panel_generation(history)
    if _bp:
        _passed = [r.generation for r in history.records if r.panel and panel_passed(r.panel)]
        print(f"  PANEL    : best gen {_bp[0]} at {_bp[1] * 100:.1f}% over {_bp[2]} games; beat the panel: "
              f"{_passed if _passed else 'NO generation'}  (curve: "
              f"{[(r.generation, round(panel_pooled(r.panel)[0] / max(1, panel_pooled(r.panel)[1]) * 100)) for r in history.records if r.panel]})")
    _ht = heldout_top(history)
    if _ht:                                             # 2026-10-05 B5b
        print(f"  HELD-OUT : the top 3 (the re-test candidates, in heldout_top/): "
              + " · ".join(f"gen {g} {r * 100:.1f}% of {n}" for g, r, n in _ht)
              + f"  (curve: {[(r.generation, round(panel_pooled(r.heldout)[0] / max(1, panel_pooled(r.heldout)[1]) * 100)) for r in history.records if r.heldout]})")
    return {"history": history, "league": league, "reports": reports,
            "snapshot": str(_latest) if _latest else None,
            "tp": tp_state["stats"], "tp_path": tp_state["path"], "mega_hold": mh_stats,
            "reward_v2": rv2_stats, "damage_calc": _learner_calc, "calc": calc_stats}


# ── offline dry-run demo (no server): the loop logic over synthetic generations ─
def _dry_run(n_generations: int = 6, seed: int = 0) -> None:
    """Simulate the generation loop with synthetic eval (rising then noisy then a dip),
    so the gate / promote / hold / revert / league-growth logic is visible without a
    server or the model. No torch / poke-env needed."""
    league = OpponentLeague(latest_path="battle_selfplay_gen141.pt")
    history = GenerationHistory()

    # a fake trainer/ac/refresh/restore that just record calls
    class _AC:
        pass
    ac = _AC()

    class _Trainer:
        def warmup_critic(self, trajs, n): return {"value_loss": 0.2}
        def rebase_values(self, trajs): return 0          # #23: gen-0 value rebase (no-op in dry run)
        def ppo_update(self, trajs): return {"loss": 0.1, "halted": False, "kl_to_bc": 0.01}
    trainer = _Trainer()

    # Synthetic per-gen (scripted, head-to-head-vs-champion) win-rates that drive the v2
    # frozen-champion gate through every verdict: gen0 auto-promote; hold below the 0.55 bar;
    # clear it (beat_champion); a scripted dip → scripted-collapse REVERT; a mirror erosion below
    # the champion → mirror-collapse REVERT (P2.2); then more beat_champion promotes. Mirror runs
    # at 360 games (>= min_h2h_games) so the 0.55 bar and the mirror-collapse revert can fire.
    scripted_wr = [0.55, 0.58, 0.60, 0.60, 0.30, 0.60, 0.60, 0.60][:n_generations]
    mirror_wr = [None, 0.52, 0.60, 0.50, 0.55, 0.38, 0.58, 0.58][:n_generations]
    eval_games, mirror_games = 400, 360
    calls = {"restore": 0}

    def collect_fn(ac, league, gen):
        return [object()] * 200, {"model": 4000}     # 200 fake trajectories

    def save_fn(ac, gen):
        return f"archive/checkpoints/gen{gen}.pt"

    def eval_fn(path, prev_best_path=None):
        gen = len(history.records)
        scr = scripted_wr[min(gen, len(scripted_wr) - 1)]
        wins = round(scr * eval_games)
        results = {"random": (wins // 3, eval_games // 3),
                   "max_damage": (wins // 3, eval_games // 3),
                   "heuristic": (wins - 2 * (wins // 3), eval_games - 2 * (eval_games // 3))}
        mir = mirror_wr[min(gen, len(mirror_wr) - 1)]
        if prev_best_path is not None and mir is not None:        # the mirror vs the champion
            results["prev_best"] = (round(mir * mirror_games), mirror_games)
        return results, 1000 + (scr - 0.5) * 800

    def restore_fn(ac, path): calls["restore"] += 1

    def hof_fn(candidate_path, suspects):
        # Synthetic HoF (P2.4): the candidate LOSES to its OLDEST champion (gen0) but beats the
        # rest — so once >= min_pool past champions exist (late in the run) the breadth veto
        # downgrades that promote to a HOLD (hof_reject), visible offline without a server.
        return [(s.snapshot_id, (18 if s.snapshot_id == "gen0" else 40), 60) for s in suspects]

    print("== Generation-loop dry run (no server) =====================")
    print(f"  synthetic scripted win-rate per gen: {scripted_wr}")
    print(f"  synthetic mirror   win-rate per gen: {mirror_wr}")
    print("  v2 gate: keep the champion frozen until the candidate clears the 0.55 bar vs it OR "
          "the climb plateaus; revert on a scripted collapse OR a mirror collapse (eroded below "
          "its own champion)\n")
    for _ in range(n_generations):
        rep = run_generation(ac, trainer, league, history, collect_fn=collect_fn,
                             eval_fn=eval_fn, save_fn=save_fn, restore_fn=restore_fn,
                             hof_eval_fn=hof_fn, cfg=GenConfig(warmup_updates=3))
        print_generation_report(rep)
        _h = rep.get("hof")
        if _h and _h.get("reason") != "thin_pool_skip":
            susp = "  ".join(f"{r['snapshot_id']}:{r['wins']}/{r['games']}"
                             f"{'*' if r['vetoed'] else ''}" for r in _h.get("suspects", []))
            print(f"        HoF vs past champions: {susp} -> {_h.get('reason')}")
    print(f"\n  reverts (on regression): {calls['restore']}")
    print(f"  league snapshots admitted : {len(league.snapshots)}  "
          f"({[s.snapshot_id for s in league.snapshots]})")
    print(f"  Elo curve                 : "
          f"{[(g, round(e)) for g, e in history.elo_curve()]}")
    print("============================================================")


def parse_panel(items) -> dict:
    """``--panel NAME=CKPT …`` -> ``{name: path}`` (insertion order kept). A missing file or a malformed item
    is a launch-time error (exit 2), never a panel that silently plays 0 games."""
    out = {}
    for it in items or ():
        name, sep, path = str(it).partition("=")
        if not sep or not name or not path:
            print(f"[gen] FATAL: --panel item {it!r} is not NAME=CHECKPOINT", file=sys.stderr)
            sys.exit(2)
        if not Path(path).exists():
            print(f"[gen] FATAL: --panel {name}: checkpoint not found: {path}", file=sys.stderr)
            sys.exit(2)
        out[name] = path
    return out


def parse_pinned_panel(items, flag: str = "--heldout-panel") -> Tuple[dict, dict]:
    """2026-10-05 B5b: ``NAME=CKPT[@TEAM] ...`` -> (``{name: path}``, ``{name: team}``): a member with ``@TEAM`` always
    plays that team (the frozen d39 / g18 on the served team they were trained on); one without plays random pool
    teams. A missing checkpoint or team is a launch-time error (exit 2)."""
    panel, pins = {}, {}
    for it in items or ():
        spec, at, team = str(it).partition("@")
        name, sep, path = spec.partition("=")
        if not sep or not name or not path or (at and not team):
            print(f"[gen] FATAL: {flag} item {it!r} is not NAME=CHECKPOINT[@TEAM]", file=sys.stderr)
            sys.exit(2)
        if not Path(path).exists():
            print(f"[gen] FATAL: {flag} {name}: checkpoint not found: {path}", file=sys.stderr)
            sys.exit(2)
        if team:
            import v_dance.play.run_local_battle as _RLB
            _RLB.resolve_team_path(team)               # exits loudly on a typo'd team
            pins[name] = team
        panel[name] = path
    return panel, pins


def _resolve_picker_pair(args) -> None:
    """2026-10-03 USER RULE — the PAIR: "keep team picker with the battle neural networks in reinforcement learning and
    treat them like 1 neural network since they both work best when paired with the one they trained with" (the 10-03
    split test: gen39's net + its picker 77.0 % = g50 + first-4, but either half swapped out loses it).

    Every live RL run trains the battle net TOGETHER with its picker: ``--learner-tp`` defaults to ``--ckpt``'s
    co-trained picker (its verified pairing sidecar, ``tp_learning.paired_tp_for``) and ``--tp-learn`` turns on with
    it. No pair and no ``--learner-tp`` → FATAL (exit 2): pass a picker (it then trains with the net), or
    ``--no-picker-in-loop`` to train the battle net alone ON PURPOSE. ``--tp-fixed`` keeps the paired picker frozen."""
    from v_dance.selfplay.tp_learning import paired_tp_for
    if getattr(args, "no_picker_in_loop", False):
        if getattr(args, "learner_tp", None):
            print("[gen] FATAL: --no-picker-in-loop contradicts --learner-tp", file=sys.stderr)
            sys.exit(2)
        print("[gen] ⚠ the PAIR rule is OFF (--no-picker-in-loop): the battle net trains WITHOUT a picker "
              "(the first-4 roster heuristic) — it will then play best with first-4, not with any picker")
        return
    if not getattr(args, "learner_tp", None):
        tp = paired_tp_for(args.ckpt) if getattr(args, "ckpt", None) else None
        if not tp:
            print(f"[gen] FATAL: the PAIR rule — --ckpt {args.ckpt} has no co-trained picker (no verified "
                  f"<ckpt>.tp.json). Pass --learner-tp <picker> (it trains WITH the net from here on), or "
                  f"--no-picker-in-loop to train the battle net alone on purpose.", file=sys.stderr)
            sys.exit(2)
        args.learner_tp = tp
        print(f"[gen] the PAIR rule: --ckpt's co-trained picker {tp} → --learner-tp (the two train as one)")
    if not getattr(args, "tp_learn", False) and not getattr(args, "tp_fixed", False):
        args.tp_learn = True
        print("[gen] the PAIR rule: --tp-learn ON — the picker learns with the battle net "
              "(--tp-fixed keeps it frozen)")


def _launch_live(args):
    """``--live`` / ``--wizard`` entry: the PREFLIGHT (2026-09-30, ``v_dance/selfplay/preflight.py``)
    first when wanted — a ~minutes-long mini run through every code path the long run will hit — and
    the real run only if it passes."""
    from v_dance.selfplay import preflight as PF
    _resolve_picker_pair(args)                         # 2026-10-03 USER RULE: the picker + the net are ONE network
    if PF.wanted(args):
        if not PF.run_preflight(args, _launch_live_core):
            sys.exit(3)
        if getattr(args, "preflight_only", False):
            return None
    return _launch_live_core(args)


def _launch_live_core(args):
    """Apply the resource budget + build the configs and run the live generation loop for a
    parsed ``args`` namespace. Shared by ``--live`` and the ``--wizard`` interactive launcher."""
    import logging as _logging
    _logging.basicConfig(level=_logging.DEBUG if args.verbose else _logging.WARNING)
    if not args.verbose:
        _logging.getLogger("poke_env").setLevel(_logging.WARNING)
        _logging.getLogger("websockets").setLevel(_logging.WARNING)
    if not Path(args.ckpt).exists():
        print(f"[gen] checkpoint not found: {args.ckpt}", file=sys.stderr)
        sys.exit(2)
    n_gen = None if args.generations <= 0 else args.generations   # 0 => run until stopped
    # Resource caps (sec 20 / 3c.8): CPU thread cap + parallel-collection worker count
    # (3c.8c) + the GPU PPO-update device & VRAM cap (3c.8b) — all enforced here.
    from v_dance.selfplay.resources import ResourceBudget, apply_resource_budget, summarize
    try:
        _rb = apply_resource_budget(
            ResourceBudget(max_cpu_fraction=args.max_cpu_fraction, max_cores=args.max_cores,
                           max_vram_gb=args.max_vram_gb, device=args.device),
            set_threads=True, enforce_vram=True)
    except ValueError as e:
        print(f"[gen] resource budget error: {e}", file=sys.stderr)
        sys.exit(2)
    _ppo_ov = dict(getattr(args, "run_cfg_ppo", None) or {})    # CLI > --config ppo section
    if args.value_loss_mode is not None:
        _ppo_ov["value_loss_mode"] = args.value_loss_mode
    ppo_cfg, train_cfg = build_train_configs(
        kl_coef=args.kl_coef, target_kl_bc=args.target_kl_bc,
        tau=args.tau_start, min_ev=args.min_ev,
        gimmick_kl_weight=args.gimmick_kl_weight, opp_aux_coef=args.opp_aux_coef,
        target_kl_relax_per_gen=args.target_kl_relax,
        target_kl_max=args.target_kl_max,
        ppo_overrides=_ppo_ov or None,
        train_overrides=getattr(args, "run_cfg_train", None))   # gen-0 tau; collect_fn re-sets per gen
    # train = full archetype-rich pool; eval = controlled set (sec 15). --teams (deprecated)
    # overrides BOTH with an explicit list.
    train_pool = resolve_train_pool(args.teams if args.teams else args.train_teams,
                                    reg=args.battle_format)
    eval_pool = resolve_eval_pool(args)
    if not train_pool:
        print("[gen] no training teams found under teams/Champions/ — add team files "
              "or pass --train-teams <names>", file=sys.stderr)
        sys.exit(2)
    # W2 (2026-09-03): resolve the own seat against the TRAINING pool (so chunks carry one
    # consistent team string) and build the opponent-seat weights once, at launch.
    _own, _opp_w = args.own_team, None
    if _own:
        from v_dance.eval.gauntlet import canonical_own_team, observed_team_weights
        _own = canonical_own_team(_own, train_pool)
        if args.opp_weights == "observed":
            _opp_w = observed_team_weights([t for t in train_pool if t != _own])
    # 2026-10-02 DRILLS (v_dance/selfplay/drills.py): a targeted opponent pool (+ opponent pressure + a scoreboard)
    _drill = None
    if getattr(args, "drill", None):
        if not _own:
            print("[gen] FATAL: --drill needs --own-team (the drill is built around OUR team's weaknesses)",
                  file=sys.stderr)
            sys.exit(2)
        import v_dance.play.run_local_battle as _RD
        from v_dance.selfplay.drills import setup_drill
        try:
            _drill = setup_drill(args.drill, own_team_path=str(_RD.resolve_team_path(_own)),
                                 team_pool=train_pool, bias=float(getattr(args, "drill_bias", 2.5)))
        except (ValueError, OSError, SystemExit) as exc:
            print(f"[gen] FATAL: --drill {args.drill!r}: {exc}", file=sys.stderr)
            sys.exit(2)
        if args.opp_weights == "observed":
            print("[gen] note: --drill replaces --opp-weights observed (the drill sets the opponent weights)")
        _opp_w = _drill.opp_weights
    print(f"== Live generation run: {n_gen if n_gen else 'until-stop'} gen x "
          f"{args.games} games (eval {args.eval_battles if args.eval_battles is not None else 'auto'}/opp"
          f"{f', max {args.hours}h' if args.hours else ''}) ==")
    _tau_desc = (f"tau {args.tau_start}->{args.tau} over {args.tau_anneal_gens} gens"
                 if args.tau_anneal_gens > 0 and args.tau_start != args.tau
                 else f"tau={args.tau} (flat)")
    # #3: print the EFFECTIVE resolved config (CLI > --config > launcher default), not the raw args
    # (which are now None when unset and would crash on `<= 0`).
    print(f"   exploration (sec 12): KL-to-BC coef={ppo_cfg.kl_coef} "
          f"target_kl_bc={'off' if not train_cfg.target_kl_from_bc else train_cfg.target_kl_from_bc} "
          f"min_ev={'off' if train_cfg.min_explained_variance is None else train_cfg.min_explained_variance} {_tau_desc}")
    if getattr(args, "no_mirror_revert", False):       # 10-01: the one-team mirror can no longer reset the learner
        args.run_cfg_gate = {**(getattr(args, "run_cfg_gate", None) or {}), "mirror_revert": False}
    _gc = GateConfigV2(**(getattr(args, "run_cfg_gate", None) or {}))
    # #06: a sub-floor --mirror-battles SILENTLY disables beat_champion AND mirror-collapse-revert (both
    # require the games floor), leaving only the plateau-reanchor backstop active on a noisy small sample.
    # Refuse a real run below the floor unless the operator explicitly opts in for a smoke.
    _mirror_floor = max(_gc.min_h2h_games, _gc.mirror_collapse_min_games if _gc.mirror_revert else 0)
    if args.mirror_battles < _mirror_floor:
        _m = (f"--mirror-battles={args.mirror_battles} < gate floor (min_h2h_games={_gc.min_h2h_games}, "
              f"mirror_collapse_min_games={_gc.mirror_collapse_min_games}): beat_champion AND "
              f"mirror-collapse-revert are DISABLED — only plateau-reanchor + scripted-collapse remain.")
        if args.allow_undersized_mirror or getattr(args, "dry_run", False):
            print(f"[gen] WARNING: {_m}  (--allow-undersized-mirror/--dry-run set — SMOKE only.)",
                  file=sys.stderr)
        else:
            print(f"[gen] FATAL: {_m}\n      Use --allow-undersized-mirror for a deliberate smoke, or raise "
                  f"--mirror-battles to >= {_mirror_floor}.", file=sys.stderr)
            sys.exit(2)
    print(f"   gate (sec 16): frozen-champion ladder — beat_champion >= {_gc.promote_threshold:.2f} over "
          f"{args.mirror_battles} mirror games; mirror-collapse revert "
          f"{('< %.2f' % (0.5 - _gc.mirror_collapse_margin)) if _gc.mirror_revert else 'OFF (--no-mirror-revert: a collapse only holds)'}; "
          f"prev_best mirror = {'ON' if args.prev_best else 'OFF (pure scripted ladder)'}")
    print(f"   HoF (Phase 2): {'ON' if args.hof else 'OFF'} — not-lose to last {args.hof_champions} "
          f"past champions @ {args.hof_games} games each"
          + ("  [--hof-override: rejects logged, NOT blocking]" if args.hof_override else ""))
    if _own:
        _top = sorted(((v, k) for k, v in (_opp_w or {}).items()), reverse=True)[:5]
        print(f"   W2 own seat (2026-09-03): {Path(_own).name} on the MODEL seat every game; "
              f"collection mirror {args.own_mirror:.0%}; opponent seat = {args.opp_weights}"
              + (f" (heaviest: {', '.join(Path(k).name for _v, k in _top)})" if _top else ""))
        if _drill is not None:
            print(f"   DRILL (10-02): {_drill.drill.name} — {_drill.pool.summary()}")
            print(f"   DRILL pressure: " + (f"{_drill.pressure} @ +{_drill.bias:g} on snapshot/clone opponents "
                                                "(the recording learner + 'latest' are never biased)"
                                                if _drill.pressure else "OFF (--drill-bias 0 or the drill has none)")
                  + "; the DRILL scoreboard prints under every generation")
            if args.league_clones and bool(getattr(args, "clone_own_teams", True)):
                print("[gen] WARNING: --drill with --league-clones: mapped clones play THEIR archetype teams, "
                      "not the drill's — add --no-clone-own-teams for a pure drill pool", file=sys.stderr)
        print(f"   W2 eval: own seat vs the {len(eval_pool)}-team eval pool; champion mirror + HoF "
              f"own-vs-own. Promoted gens "
              + (f"REGISTERED as bandit arms '{args.register_prefix}<N>' in "
                 f"{Path(args.bandit_config).name if args.bandit_config else 'serve_bandit.json'}"
                 if args.register_arms else "NOT registered (--register-arms is off)") + ".")
    _cw = args.collect_workers if args.collect_workers else _rb["workers"]
    print(f"   resources (sec 20): {summarize(_rb)}")
    _upd = "PPO update on GPU (VRAM capped)" if _rb["device"] == "cuda" else "CPU PPO update"
    print(f"   hybrid (3c.8): {_upd}; collection on CPU, {_cw} parallel battles "
          f"(eval {_rb['workers']}).")
    if args.collect_procs and args.collect_procs > 1:
        print(f"   multicore (14b): collection across {args.collect_procs} PROCESSES x "
              f"{args.collect_async} battles each (~{args.collect_procs * args.collect_async} "
              f"concurrent, ~{round(args.collect_procs * 0.6, 1)}GB RAM) — GIL-free per process "
              f"(probe 14a ~5x). [supersedes --collect-workers]")
    _panel = parse_panel(getattr(args, "panel", None))
    _heldout, _heldout_pins = parse_pinned_panel(getattr(args, "heldout_panel", None))   # 2026-10-05 B5b
    if _heldout:
        print(f"   HELD-OUT PANEL (B5b): every gen also plays {getattr(args, 'heldout_battles', 100)} games vs EACH of "
              + ", ".join(n + (f"@{_heldout_pins[n]}" if n in _heldout_pins else " (pool teams)") for n in _heldout)
              + f" - the learner on {getattr(args, 'own_team', None) or 'random pool teams'}; never trained against; "
                "the top 3 by it are kept in <archive>/heldout_top/")
    _panel_pool = None
    if _panel:
        import v_dance.play.run_local_battle as _R
        from v_dance.formats import default_format as _dfmt
        _panel_pool = sorted(_R.discover_teams(reg=args.battle_format or _dfmt())) or train_pool   # this reg's own teams
        print(f"   PANEL (10-01): every gen also plays {args.panel_battles} games vs EACH of "
              f"{', '.join(_panel)} on random {len(_panel_pool)}-team pairings, in the eval's parallel batch; "
              f"stop after {args.panel_patience} gens in a row that don't beat it (0 = never)")
    _stale = int(getattr(args, "stop_after_stale", 0) or 0)
    print(f"   plateau stop: "
          + (f"end the run after {_stale} gens with no REAL new champion (re-anchors don't count)"
             if _stale > 0 else "OFF (--stop-after-stale 0)"))
    return run_live_generations(
        Path(args.ckpt), n_generations=n_gen, team_pool=train_pool,
        eval_team_pool=eval_pool,
        team_chooser=args.team_chooser, archive_dir=args.archive,
        gen_cfg=GenConfig(n_games=args.games, warmup_updates=args.warmup,
                          gate=GateConfig(use_prev_best=args.prev_best),
                          gate_v2=GateConfigV2(**(getattr(args, "run_cfg_gate", None) or {})),
                          hof=HoFConfig(enabled=args.hof, n_champions=args.hof_champions,
                                        games_per_snapshot=args.hof_games, override=args.hof_override)),
        ppo_cfg=ppo_cfg, train_cfg=train_cfg,
        tau_start=args.tau_start, tau_end=args.tau, tau_anneal_gens=args.tau_anneal_gens,
        seed=args.seed, eval_battles=args.eval_battles, mirror_battles=args.mirror_battles,
        device=_rb["device"], n_workers=_rb["workers"], collect_workers=args.collect_workers,
        collect_procs=args.collect_procs, collect_async_per_proc=args.collect_async,
        manage_server=not args.no_server, resume_from=args.resume,
        resume_gen=args.resume_gen, keep_snapshots=args.keep_snapshots,
        save_replays=args.save_replays, keep_replay_buffers=args.keep_replay_buffers,
        restart_server_every=args.restart_server_every, n_servers=args.servers,
        spawn_rooms=args.spawn_rooms,
        own_team=_own, own_mirror_frac=args.own_mirror, opp_weights=_opp_w,
        league_clones=args.league_clones or (), clone_frac=args.clone_frac,
        stop_after_stale=_stale, cover_kinds=bool(getattr(args, "cover_kinds", False)),
        clone_own_teams=bool(getattr(args, "clone_own_teams", True)),
        panel=_panel or None, panel_battles=int(getattr(args, "panel_battles", 100) or 0),
        panel_patience=int(getattr(args, "panel_patience", 0) or 0), panel_team_pool=_panel_pool,
        register_arms=args.register_arms, register_prefix=args.register_prefix,
        bandit_config=args.bandit_config, drill=_drill,
        learner_tp=getattr(args, "learner_tp", None), tp_learn=bool(getattr(args, "tp_learn", False)),
        tp_cfg=_tp_cfg_from_args(args), mega_hold=_mega_hold_cfg_from_args(args),
        reward_v2=bool(getattr(args, "reward_v2", False)),
        damage_calc=getattr(args, "damage_calc", None),
        heldout=_heldout or None, heldout_battles=int(getattr(args, "heldout_battles", 100) or 0),
        heldout_pins=_heldout_pins or None,
        snapshot_path=args.snapshot, max_hours=args.hours)


def register_promoted_gen(config_path, *, battle_ckpt, generation: int, prefix: str, own_team=None,
                          base_ckpt=None) -> dict:
    """W2: hand a PROMOTED generation to the serve-side bandit as an argmax arm. 2026-10-03 (picker in the loop):
    the arm carries the generation's PAIRED picker (``<archive>/tp/tp_genN.pt``) as its ``tp_ckpt`` when it has
    one, so the ladder serves the battle net with the picker it was trained with; otherwise the deployed picker."""
    from v_dance.ladder.update import register_arm, repo_relative
    from v_dance.selfplay.tp_learning import paired_tp_for
    tp = paired_tp_for(battle_ckpt)
    return register_arm(config_path, name=f"{prefix}{generation}", battle_ckpt=battle_ckpt, tau=0.0,
                        note=(f"W2 era-5b: PROMOTED generation {generation} "
                              f"(own seat {Path(own_team).name if own_team else 'pool'}, "
                              f"base {Path(base_ckpt).parent.name if base_ckpt else '?'})"
                              + (f" + its co-trained picker {Path(tp).name}" if tp else "")
                              + " - the ladder decides"),
                        **({"tp_ckpt": repo_relative(tp)} if tp else {}))


def _mega_hold_cfg_from_args(args):
    """2026-10-03: the mega-hold exploration knobs → MegaHoldConfig (None when both probabilities are 0 / unset)."""
    p = float(getattr(args, "mega_hold_p", 0.0) or 0.0)
    pw = getattr(args, "mega_hold_p_weather", None)
    pw = p if pw is None else float(pw)
    if p <= 0.0 and pw <= 0.0:
        return None
    from v_dance.selfplay.mega_hold import MegaHoldConfig
    return MegaHoldConfig(p=p, p_weather=pw, kmin=int(getattr(args, "mega_hold_kmin", 2)),
                          kmax=int(getattr(args, "mega_hold_kmax", 6)),
                          end_on_weather=not bool(getattr(args, "mega_hold_keep_on_weather", False)),
                          w_min=float(getattr(args, "mega_hold_w_min", 0.0) or 0.0))


def _tp_cfg_from_args(args):
    """2026-10-03: the picker-in-the-loop knobs → TPLearnConfig (None when no --learner-tp)."""
    if not getattr(args, "learner_tp", None):
        return None
    from v_dance.selfplay.tp_learning import TPLearnConfig
    return TPLearnConfig(tau=float(args.learner_tp_tau), eps=float(args.learner_tp_eps), lr=float(args.tp_lr),
                         epochs=int(args.tp_epochs), batch=int(args.tp_batch), kl_coef=float(args.tp_kl_coef),
                         ent_coef=float(args.tp_ent_coef), clip=float(args.tp_clip),
                         seed=int(getattr(args, "seed", 0) or 0))


def _wizard_eval_team_selection(args, ask, ask_yn, repo_root):
    """Wizard sub-step: choose the EVAL team pool — the controlled teams the gate
    scores AND you spectate each gen. Either PICK your own via the native file
    explorer, OR choose a COUNT sampled from the full Champions pool; blank/no keeps
    the curated default archetype set. Mutates ``args`` in place (pick_eval_teams /
    eval_teams_dir / n_eval_teams) — exactly the knobs resolve_eval_pool() reads.
    ``ask``/``ask_yn`` are injected (the _wizard closures) so this is unit-testable
    without driving the whole interactive wizard."""
    args.pick_eval_teams = ask_yn(
        "Pick your own EVAL teams via the file explorer? "
        "(multi-select; N = choose a count or keep the default next)", False)
    if not args.pick_eval_teams:
        n_eval = ask("How many EVAL teams to use?", None,
                     "6 = sample 6 from the full Champions pool; blank = curated default set", int)
        if n_eval:
            args.eval_teams_dir = str(repo_root / "teams" / "Champions")   # sample N from the FULL pool
            args.n_eval_teams = n_eval
    return args


def _wizard(ap):
    """Interactive launcher so you don't have to memorise the flags: prompts for the key run
    parameters (with examples), echoes the equivalent command for next time, and returns the
    args namespace (everything not prompted keeps its default). Triggered by ``--wizard`` or by
    running the module with NO arguments in a terminal."""
    args = ap.parse_args(["--live"])     # start from all defaults, with live=True

    def _read(prompt):
        try:
            return input(prompt)
        except EOFError:                     # no interactive input -> don't hang / don't auto-launch
            print("\n  (no input available; run with explicit flags, e.g. "
                  "--live --generations 0 --hours 8 --max-vram-gb 4)")
            sys.exit(0)

    def ask(label, default, example=None, cast=str):
        shown = "auto/none" if default is None else default
        ex = f"   (e.g. {example})" if example is not None else ""
        raw = _read(f"  {label} [{shown}]{ex}: ").strip()
        if raw == "":
            return default
        try:
            return cast(raw)
        except Exception:
            print(f"    ! couldn't parse {raw!r}; keeping {shown}")
            return default

    def ask_yn(label, default=False):
        raw = _read(f"  {label} [{'Y/n' if default else 'y/N'}]: ").strip().lower()
        return default if raw == "" else raw in ("y", "yes")

    print("\n=== Victory-Dance self-play launcher ===")
    print("Press Enter to accept the [default]. Overnight = Generations 0 + an Hours cap.\n")
    args.generations = ask("Generations (0 = run until you press Ctrl-C)", 0,
                           "5 for a fixed count, 0 for overnight", int)
    args.hours = ask("Hour cap (stops cleanly between gens)", None,
                     "8 for an 8-hour overnight; blank = no cap", float)
    args.games = ask("Self-play games per generation", 300,
                     "300 normal, 50 for a quick test (sec 16)", int)
    args.eval_battles = ask("Eval battles per scripted opponent", None,
                            "blank = auto full coverage (60/opp); 12 for a fast test", int)
    _wizard_eval_team_selection(args, ask, ask_yn, _REPO_ROOT)
    args.max_cpu_fraction = ask("Max CPU fraction (of physical cores)", 0.5,
                                "0.5 = half your cores", float)
    args.collect_workers = ask("Collection workers (concurrent battles)", None,
                               "12 to use collection's CPU headroom; blank = cap", int)
    args.collect_procs = ask("Collection PROCESSES (multicore; 1 = single-process asyncio)", 1,
                             "4-6 to bypass the GIL (~5x, probe 14a); ~0.6GB RAM each", int)
    args.save_replays = ask_yn("Save spectator replays as playable .html? (under "
                               "live/<stamp>/gen_N/{replays,eval}/<tag>.html; N = deleted on finish)", False)
    args.max_vram_gb = ask("Max VRAM GB for the GPU update", None,
                           "4 (of 8 GB); blank = uncapped", float)
    args.mirror_battles = ask("Mirror battles vs the champion (the 0.55 beat_champion bar)", 360,
                              "360 = the calibrated floor (P2.1); 48 for a fast SMOKE", int)
    # #2: a sub-floor mirror disables beat_champion + mirror-collapse-revert; _launch_live hard-stops
    # unless --allow-undersized-mirror. Since the wizard offers a smoke value, auto-opt-in here so the
    # interactive flow doesn't end in a FATAL exit (and echo the flag in the printed command below).
    _floor = max(GateConfigV2().min_h2h_games, GateConfigV2().mirror_collapse_min_games)
    if args.mirror_battles < _floor:
        args.allow_undersized_mirror = True
        print(f"  (note: mirror_battles {args.mirror_battles} < gate floor {_floor} -> SMOKE mode: "
              f"beat_champion + mirror-collapse-revert OFF; adding --allow-undersized-mirror.)")
    args.prev_best = ask_yn("Use the prev_best head-to-head promotion bar? "
                            "(promotes past a scripted plateau; N = pure scripted ladder)", True)
    args.hof = ask_yn("Run the Hall-of-Fame breadth check on a promote? (also require beating "
                      "your last few PAST champions, not just the current one — catches cycling)", True)
    if args.hof:
        args.hof_champions = ask("  How many past champions must the candidate beat", 5,
                                 "5 (cap ~8); excludes the current champion the mirror tests", int)
    if ask_yn("Resume the previous run (continue training)?", False):
        from v_dance.selfplay import resume as RS
        avail = [g for g, _ in RS.list_snapshots(args.archive)]
        if avail:
            print(f"    available generations: {avail}")
            args.resume_gen = ask("  From which generation (blank = latest)", "latest",
                                  f"{avail[-1]} = latest; an earlier one rolls back", str)
        else:
            print(f"    ! no per-gen snapshots in {args.archive} — starting FRESH from base BC.")
            args.resume_gen = None
    else:
        args.resume_gen = None
    args.verbose = ask_yn("Verbose (-v) logging?", True)

    parts = ["python -m v_dance.selfplay.generation --live",
             f"--generations {args.generations}", f"--games {args.games}",
             f"--max-cpu-fraction {args.max_cpu_fraction}"]
    if args.hours:
        parts.append(f"--hours {args.hours}")
    if args.eval_battles is not None:
        parts.append(f"--eval-battles {args.eval_battles}")
    if getattr(args, "pick_eval_teams", False):
        parts.append("--pick-eval-teams")
    elif getattr(args, "eval_teams_dir", None):
        parts.append(f'--eval-teams-dir "{args.eval_teams_dir}"')
    if getattr(args, "n_eval_teams", None):
        parts.append(f"--n-eval-teams {args.n_eval_teams}")
    if args.mirror_battles != 360:
        parts.append(f"--mirror-battles {args.mirror_battles}")
    if getattr(args, "allow_undersized_mirror", False):
        parts.append("--allow-undersized-mirror")
    if args.collect_workers:
        parts.append(f"--collect-workers {args.collect_workers}")
    if args.collect_procs and args.collect_procs > 1:
        parts.append(f"--collect-procs {args.collect_procs}")
    if args.save_replays:
        parts.append("--save-replays")
    if args.max_vram_gb is not None:
        parts.append(f"--max-vram-gb {args.max_vram_gb}")
    if not args.prev_best:
        parts.append("--no-prev-best")
    if not args.hof:
        parts.append("--no-hof")
    elif args.hof_champions != 5:
        parts.append(f"--hof-champions {args.hof_champions}")
    if args.resume_gen:
        parts.append(f"--resume-gen {args.resume_gen}")
    elif args.resume:
        parts.append(f"--resume {args.resume}")
    if args.verbose:
        parts.append("-v")
    print("\n  Equivalent command (copy this to skip the wizard next time):")
    print("    " + " ".join(parts) + " 2> artifacts/logs/gen.log\n")
    if not ask_yn("Start now?", True):
        print("Aborted - no run started.")
        sys.exit(0)
    print()
    return args


if __name__ == "__main__":
    # Re-exec as a MODULE (`python -m v_dance.selfplay.generation`) when launched
    # as a bare script path (`python .../generation.py`). Running the file directly
    # puts the script's own dir on sys.path[0] and leaves __package__ unset, so the
    # multiprocessing collection workers (spawn on Windows) would import this module
    # differently than the parent. Re-execing through -m makes the package context +
    # the spawn import path identical to the documented launch (project convention:
    # launch via -m so workers don't orphan/mis-import). The child inherits stdin/
    # stdout so the interactive wizard still works; on Ctrl-C the signal reaches the
    # child (it shuts down cleanly), and we wait for it before exiting.
    if not __package__:
        import subprocess
        _child = subprocess.Popen(
            [sys.executable, "-m", "v_dance.selfplay.generation", *sys.argv[1:]])
        try:
            _rc = _child.wait()
        except KeyboardInterrupt:
            _rc = _child.wait()
        raise SystemExit(_rc)

    # Windows consoles default to cp1252, which can't encode the unicode in our
    # help text / eval output (≈, →, accented mon names like Flabébé). Reconfigure
    # to utf-8 so neither --help nor a long run crashes with UnicodeEncodeError
    # (same idiom as bulk_parse_replays.py / the scrapers).
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass

    import argparse

    from v_dance.play.model_io import DEFAULT_BC_CHECKPOINT, DEFAULT_TP_CHECKPOINT  # shared prod paths
    ap = argparse.ArgumentParser(description="Generation loop (3c.3)")
    ap.add_argument("--config", default=None,
                    help="JSON run-config to override defaults for EVERY knob — including ones "
                         "not otherwise on the CLI (actor_lr, entropy_coef, clip_eps, ppo_epochs, "
                         "gate thresholds, ...). Sections: generation / ppo / train / gate. An "
                         "explicit CLI flag still beats the file. See config.example.json. "
                         "(--config alone implies a live run.)")
    ap.add_argument("--dump-config", nargs="?", const="", default=None, metavar="PATH",
                    help="print the FULL default run-config (generation/ppo/train/gate — every key "
                         "+ its current default) as JSON and exit; with a PATH, write it there. A "
                         "ready template for --config and the schema source for the launcher UI.")
    ap.add_argument("--dry-run", action="store_true",
                    help="simulate the loop with synthetic eval (no server / model)")
    ap.add_argument("--live", action="store_true",
                    help="run REAL generations on the local Showdown server")
    ap.add_argument("--wizard", action="store_true",
                    help="interactive launcher — prompts for the run parameters with examples "
                         "(also the default when you run the module with NO arguments in a terminal)")
    ap.add_argument("--generations", type=int, default=6)
    ap.add_argument("--games", type=int, default=100, help="self-play games per generation")
    ap.add_argument("--eval-battles", type=int, default=None,
                    help="gauntlet battles per scripted opponent (split across the eval "
                         "team-pairs). DEFAULT auto-sizes to 2*N*(N-1) = full both-orientation "
                         "side-balanced coverage of the eval pool (6 teams => 60/opp, ~180 "
                         "games/gen). Pass a small int (e.g. 12) for a fast UI smoke.")
    ap.add_argument("--mirror-battles", type=int, default=360,
                    help="head-to-head battles vs the CHAMPION for the v2 gate's 0.55 bar (sec 16). "
                         "Default 360 (>= the gate's min_h2h_games=360 floor; P2.1 gate_sim: the 0.55 "
                         "bar needs ~360 to hold false-promote ~3%% AND the mirror-collapse revert "
                         "needs it). The scripted ladder stays at --eval-battles; only the mirror is bumped.")
    ap.add_argument("--allow-undersized-mirror", action="store_true",
                    help="permit --mirror-battles BELOW the gate floor (min_h2h_games / "
                         "mirror_collapse_min_games). Below it, beat_champion AND mirror-collapse-revert "
                         "are DISABLED (only plateau-reanchor + scripted-collapse remain) — for a fast "
                         "SMOKE only (#06). Without this flag a sub-floor mirror is a hard error.")
    ap.add_argument("--warmup", type=int, default=5, help="critic-only warm-up updates (gen 0)")
    ap.add_argument("--ckpt", default=str(DEFAULT_BC_CHECKPOINT))
    ap.add_argument("--train-teams", nargs="+", default=["all"],
                    help="TRAINING team pool: 'all' (default) = every team under "
                         "teams/Champions/ (archetype-rich draw, sec 15; auto-picks up "
                         "M-B teams as added); or explicit names/paths")
    ap.add_argument("--eval-teams", nargs="+", default=list(DEFAULT_EVAL_TEAMS),
                    help="controlled, side-balanced EVAL pool the gauntlet gate judges on")
    ap.add_argument("--pick-eval-teams", action="store_true",
                    help="pick the EVAL teams via the native OS file explorer (multi-select; "
                         "Cancel falls back to the default eval set). Choose a strategy showcase "
                         "(perish trap / sand / rain / sun) to score + SPECTATE each generation.")
    ap.add_argument("--eval-teams-dir", default=None,
                    help="use every team paste under this folder as the EVAL pool.")
    ap.add_argument("--n-eval-teams", type=int, default=None,
                    help="cap the EVAL pool to this many teams (sampled, seeded by --seed).")
    ap.add_argument("--teams", nargs="+", default=None,
                    help="(deprecated) set BOTH the train and eval pools to this explicit list")
    ap.add_argument("--team-chooser", default=str(DEFAULT_TP_CHECKPOINT))
    ap.add_argument("--archive", default=str(_REPO_ROOT / "artifacts" / "self_play_archive"))
    ap.add_argument("--tau", type=float, default=1.0,
                    help="FINAL/baseline collection temperature the anneal settles to (also the "
                         "PPO recompute temperature each gen — kept == collection, 3c.7a)")
    ap.add_argument("--tau-start", type=float, default=1.3,
                    help="INITIAL collection temperature for early exploration (sec 12); anneals "
                         "linearly to --tau over --tau-anneal-gens. Set == --tau to disable.")
    ap.add_argument("--tau-anneal-gens", type=int, default=12,
                    help="generations to anneal tau from --tau-start down to --tau (0 = no anneal)")
    ap.add_argument("--kl-coef", type=float, default=None,
                    help="KL-to-BC penalty weight (sec 12: >0 preserves the BC prior so PPO "
                         "can't crush rare tactics; 0 = off). Default unset -> use the --config ppo "
                         "value, else the launcher default 0.5 (#3: unset no longer clobbers --config).")
    ap.add_argument("--gimmick-kl-weight", type=float, default=None,
                    help="per-head KL scale for the MEGA (gimmick) head ONLY (<1.0 loosens the "
                         "BC anchor so RL can un-learn the 'always mega turn 1' bias). Default "
                         "None = use the --config value, else PPOConfig's 1.0.")
    ap.add_argument("--opp-aux-coef", type=float, default=None,
                    help="Level-A aux opponent-prediction CE weight (>0 shapes the trunk to be "
                         "opponent-predictive; needs an --aux-opp-head anchor). Default None = "
                         "use the --config value, else PPOConfig's 0.0 (off).")
    ap.add_argument("--value-loss-mode", default=None, choices=["bce", "huber"],
                    help="critic value loss: 'bce' (win-prob, default) | 'huber'. Default None = use the "
                         "--config ppo value, else 'bce'.")
    ap.add_argument("--target-kl-bc", type=float, default=None,
                    help="early-halt a generation if mean KL(BC||new) exceeds this "
                         "(warm-start-collapse guard); <=0 disables. Default unset -> --config train "
                         "value, else the launcher default 0.15 (#3: unset no longer clobbers --config).")
    ap.add_argument("--target-kl-relax", type=float, default=None,
                    help="relax --target-kl-bc by this much PER GENERATION (sec 12: the static "
                         "BC anchor's KL grows as a stronger champion drifts, so a fixed bar "
                         "would eventually halt good gens; unset/0 = fixed). Default unset -> --config value, else 0.")
    ap.add_argument("--target-kl-max", type=float, default=None,
                    help="cap for the relaxed --target-kl-bc threshold (default uncapped)")
    ap.add_argument("--min-ev", type=float, default=None,
                    help="early-halt if critic explained-variance falls below this "
                         "(value-collapse guard; default off)")
    # ── resource budget (sec 20 / 3c.8) ───────────────────────────────────────
    ap.add_argument("--max-cpu-fraction", type=float, default=0.5,
                    help="cap CPU to this fraction of PHYSICAL cores (sec 20): sets torch "
                         "threads now + the parallel-collection worker count (3c.8c). Default 0.5")
    ap.add_argument("--max-cores", type=int, default=None,
                    help="explicit worker/thread count (overrides --max-cpu-fraction)")
    ap.add_argument("--collect-workers", type=int, default=None,
                    help="concurrent COLLECTION battles (3c.8c); defaults to the CPU-cap "
                         "worker count. Collection is latency-bound (~30%% CPU at 6) so you "
                         "can set this HIGHER (e.g. 12) to use the headroom; eval stays capped.")
    ap.add_argument("--spawn-rooms", type=int, default=0,
                    help="W2 throughput (2026-09-03): with --collect-procs > 1, each worker pair plays through "
                         "the SERVER-SIDE spawner keeping this many rooms alive (rlspawn plugin) instead of the "
                         "challenge protocol. 0 = challenge path (default).")
    ap.add_argument("--own-team", default=None,
                    help="W2 single-team specialist (2026-09-03): play THIS team on the model seat "
                         "in EVERY collection and eval game; the opponent seat still draws from the "
                         "pool. Default off = the symmetric both-orientations pairing.")
    ap.add_argument("--own-mirror", type=float, default=0.2,
                    help="with --own-team: the share of COLLECTION games played as the own-vs-own "
                         "MIRROR (where Trick Room / Helping Hand self-coordination is learned). "
                         "Default 0.2. The eval mirror is --mirror-battles, unaffected.")
    ap.add_argument("--opp-weights", default="uniform", choices=["uniform", "observed"],
                    help="with --own-team: how the OPPONENT seat is drawn from the training pool. "
                         "'observed' weights each team by the mean ladder usage of its six species "
                         "(data/observed_meta_<reg>.json, floored at 3%%); 'uniform' = equal shares.")
    ap.add_argument("--drill", default=None,
                    help="2026-10-02 DRILL league: a targeted opponent pool (+ opponent pressure + a per-gen "
                         "scoreboard) around --own-team. 'field' = weather + terrain control; "
                         "'focus:opp=rillaboom,mon=salamence' = a species drill; args after ':' (e.g. "
                         "'field:neutral=0.2'). Needs --own-team and --collect-procs >= 2.")
    ap.add_argument("--drill-bias", type=float, default=2.5,
                    help="strength of the drill's OPPONENT pressure (a logit nudge on snapshot/clone opponents; "
                         "0 = off). The learner is never biased.")
    ap.add_argument("--register-arms", action="store_true",
                    help="register every PROMOTED generation in config/serve_bandit.json as a "
                         "serve-side bandit arm (tau 0, adapt-rules off) so the LADDER judges it "
                         "after the next bot restart. Name = --register-prefix + the gen number.")
    ap.add_argument("--register-prefix", default="era5b_g",
                    help="arm-name prefix for --register-arms (default 'era5b_g' -> era5b_g7).")
    ap.add_argument("--bandit-config", default=None,
                    help="where --register-arms writes (default config/serve_bandit.json, the "
                         "LIVE serving config). Point a SMOKE at a throwaway copy so a promoted "
                         "test generation never reaches the bot.")
    ap.add_argument("--collect-procs", type=int, default=1,
                    help="TRUE multiprocessing collection across this many worker PROCESSES "
                         "(14b; default 1 = single-process asyncio). >1 bypasses the GIL on model "
                         "inference (~5x in probe 14a); ~0.6GB RAM each. Try 4-6. Supersedes "
                         "--collect-workers when >1.")
    ap.add_argument("--collect-async", type=int, default=3,
                    help="concurrent battles WITHIN each collection process (14b; default 3); "
                         "total concurrency ~= --collect-procs x --collect-async.")
    ap.add_argument("--max-vram-gb", type=float, default=None,
                    help="GPU memory ceiling for the PPO update (enforced via "
                         "set_per_process_memory_fraction; allocations beyond it fail loudly)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="PPO-update device (auto=GPU if present, else CPU; collection always CPU)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None,
                    help="resume from an EXPLICIT snapshot file (legacy/power-user); prefer "
                         "--resume-gen. Use the SAME --ckpt as the original run.")
    ap.add_argument("--resume-gen", default=None,
                    help="resume from a GENERATION's snapshot in <archive>/sub_checkpoints/ (#20): an "
                         "int N loads snap_gen{N}.pt and continues at N+1; 'latest' = the newest; "
                         "omitted = FRESH from --ckpt BC. (Snapshots are kept per generation.)")
    ap.add_argument("--keep-snapshots", type=int, default=25,
                    help="keep only the last N per-gen snapshots (~21 MB each; default 25 ≈ 525 MB "
                         "of rollback). 0 = keep ALL.")
    ap.add_argument("--keep-replay-buffers", type=int, default=200,
                    help="cap artifacts/replay_buffer/ to its N most-recent per-battle .jsonl traces "
                         "(the BC-era diagnostic log; NOT read by RL training). Pruned at run start + "
                         "each gen boundary so a long run can't fill the disk. Default 200; 0 = keep ALL.")
    ap.add_argument("--restart-server-every", type=int, default=20,
                    help="recycle the local Showdown server every N generations (#22c anti-bloat): it "
                         "leaks memory/rooms over a long run and by ~gen 50 the eval STALLS (slow "
                         "handshakes, stale challenges). Restarting between gens keeps it fast. "
                         "Default 20; 0 = never (only for short runs). With --servers>1 the recycle "
                         "is STAGGERED across the pool (one server per N/K gens, round-robin).")
    ap.add_argument("--servers", type=int, default=1,
                    help="run a POOL of N local Showdown servers on ports 8000..8000+N-1 (22f) and "
                         "spread the collection/eval worker processes across them, so no single "
                         "server saturates under concurrency (#22) or bloats over a long run (#22c) "
                         "— each handles ~1/N the battles. Default 1 (single shared server). A good "
                         "rule: N ~= --collect-procs / 3.")
    ap.add_argument("--save-replays", action="store_true",
                    help="SAVE finished battles as real, playable Showdown .html replays under "
                         "artifacts/.../live/<start-stamp>/gen_<N>/{replays,eval}/<tag>.html "
                         "(open in a browser) instead of deleting the live feed on finish "
                         "(default off = live-only).")
    ap.add_argument("--snapshot", default=None,
                    help="(deprecated; ignored) snapshots are now per-gen snap_gen{N}.pt in <archive>/sub_checkpoints/")
    ap.add_argument("--hours", type=float, default=None,
                    help="stop cleanly after ~this many wall-clock hours (between gens)")
    ap.add_argument("--stop-after-stale", type=int, default=25,
                    help="end the run once this many generations pass with no REAL new champion "
                         "(plateau re-anchors don't count) — saves power on a run that stopped "
                         "improving. Default 25 (calibrated on the two W2 runs); 0 = off.")
    ap.add_argument("--panel", nargs="+", default=None, metavar="NAME=CKPT",
                    help="the fixed PANEL yardstick (10-01): every generation also plays these checkpoints "
                         "(e.g. era2 + the held-out clones) on RANDOM teams for both sides, in the eval's "
                         "parallel batch (needs --collect-procs >= 2). A gen BEATS the panel when its pooled "
                         "win rate's 95 %% lower bound is above 50 %%.")
    ap.add_argument("--no-mirror-revert", action="store_true",
                    help="a MIRROR collapse (the candidate losing the one-team mirror to the frozen champion) only "
                         "HOLDS instead of reverting — the learner is never reset by it. The scripted-collapse revert "
                         "stays. Use with --panel (the fair yardstick); 10-01: the mirror reverted a panel-passing gen.")
    ap.add_argument("--heldout-panel", nargs="+", default=None, metavar="NAME=CKPT[@TEAM]",
                    help="2026-10-05 (general-strength B5b): a HELD-OUT panel the run never trains against - every gen "
                         "plays --heldout-battles games vs each, the learner on --own-team, a member with @TEAM on that "
                         "team (else random pool teams); a per-gen HELD-OUT line, <archive>/heldout_scores.jsonl, the "
                         "top 3 copied to <archive>/heldout_top/ (the re-test candidates). Needs --collect-procs >= 2")
    ap.add_argument("--heldout-battles", type=int, default=100, help="held-out games vs EACH member per generation")
    ap.add_argument("--panel-battles", type=int, default=100,
                    help="panel games vs EACH panel checkpoint per generation (default 100; 4 per team pairing)")
    ap.add_argument("--panel-patience", type=int, default=5,
                    help="end the run after this many generations in a row that do NOT beat the panel "
                         "(from the start, or since the last one that did). Default 5; 0 = never stop on it.")
    # 2026-10-03 the TEAM PICKER IN THE LOOP (v_dance/selfplay/tp_learning.py)
    ap.add_argument("--learner-tp", default=None, metavar="TP_CKPT",
                    help="the self-play LEARNER picks its four with this team picker + explores (Stage 1). "
                         "Default: none = the first-4 roster heuristic every earlier run trained on. "
                         "Needs --collect-procs >= 2.")
    ap.add_argument("--learner-tp-tau", type=float, default=0.5,
                    help="sampling temperature over the picker's set / lead-pair scores (default 0.5: v9 on Baltimore "
                         "plays its top set 58 %% of the time; 1.0 = 37 %%)")
    ap.add_argument("--learner-tp-eps", type=float, default=0.15,
                    help="eps-uniform exploration over the 15 bring sets / 6 lead pairs (default 0.15)")
    ap.add_argument("--tp-learn", action="store_true",
                    help="Stage 2: the picker TRAINS on each generation's results (PPO-clip, leave-one-out "
                         "pairing baseline, KL to the start picker); saved as <archive>/tp/tp_genN.pt")
    ap.add_argument("--tp-lr", type=float, default=3e-5)
    ap.add_argument("--tp-epochs", type=int, default=2)
    ap.add_argument("--tp-batch", type=int, default=128)
    ap.add_argument("--tp-kl-coef", type=float, default=0.1)
    ap.add_argument("--tp-ent-coef", type=float, default=0.01)
    ap.add_argument("--tp-clip", type=float, default=0.2)
    # 2026-10-03 USER RULE — the PAIR (_resolve_picker_pair): the picker trains with the battle net in every live run
    ap.add_argument("--no-picker-in-loop", action="store_true",
                    help="train the battle net WITHOUT a team picker on purpose (the pair rule's opt-out)")
    ap.add_argument("--tp-fixed", action="store_true",
                    help="keep the learner's picker FROZEN (the pair rule turns --tp-learn on by default)")
    # 2026-10-03 MEGA-HOLD exploration (v_dance/selfplay/mega_hold.py): a learner game may HOLD every mega until turn k
    # (or until a weather that is not ours is up), the forced steps importance-weighted in PPO
    ap.add_argument("--mega-hold-p", type=float, default=0.0,
                    help="P(a learner game is a mega-HOLD game) when the opponent's six has no weather setter that "
                         "fights ours (0 = off)")
    ap.add_argument("--mega-hold-p-weather", type=float, default=None,
                    help="P(hold game) when the opponent's six CAN set a weather ours cannot (default = --mega-hold-p)")
    ap.add_argument("--mega-hold-kmin", type=int, default=2, help="hold while battle turn < k, k ≥ this (2 = turn 1)")
    ap.add_argument("--mega-hold-kmax", type=int, default=6, help="… and k ≤ this")
    ap.add_argument("--mega-hold-keep-on-weather", action="store_true",
                    help="keep holding after THEIR weather is up (default: the hold ends there, so the policy can "
                         "mega to re-set ours)")
    ap.add_argument("--mega-hold-w-min", type=float, default=0.0,
                    help="floor on a forced step's importance weight π(none) (0 = exact, unbiased)")
    # 2026-10-04 REWARD v2 (v_dance/rl/reward.py + v_dance/selfplay/field_shaping.py; memory 14 'REWARD v2')
    ap.add_argument("--reward-v2", action="store_true",
                    help="REWARD v2: a loss earns back 0.25 × (their brought mons fainted)/4 (a win is +1 however it "
                         "was won) + a potential-based weather / terrain credit (0.1 per side; ownership = who can set "
                         "it from the two team sheets; fades to 0 over the run's last third) + every reward × 1/1.2; "
                         "the picker gets the same terminal value. Needs --collect-procs >= 2. Default OFF = the ±1 "
                         "reward, byte-identical.")
    ap.add_argument("--damage-calc", action=argparse.BooleanOptionalAction, default=None,
                    help="2026-10-05 (general-strength B5a): the LEARNER's damage-band numbers — --damage-calc = the "
                         "official calculator (@smogon/calc, tools/damage_calc), --no-damage-calc = the hand-written "
                         "ones; default = what --ckpt was trained on. Saved generations carry it; every frozen "
                         "opponent keeps its own (checkpoint stamp / damage_calc.json marker)")
    ap.add_argument("--preflight", default="auto", choices=["auto", "on", "off"],
                    help="before the real run, play a ~minutes-long mini run through every code path "
                         "(3 gens + a resume, every opponent incl. each clone, promote, HoF, save) and "
                         "abort if anything breaks. auto = on for runs longer than 3 generations.")
    ap.add_argument("--preflight-only", action="store_true",
                    help="run just the preflight and exit (0 = pass, 3 = fail)")
    ap.add_argument("--prev-best", action=argparse.BooleanOptionalAction, default=True,
                    help="use the prev_best head-to-head promotion bar (sec 16: lets a gen "
                         "promote past a scripted plateau by beating the accepted-best mirror). "
                         "--no-prev-best = pure scripted gate (also skips the mirror's eval games)")
    # ── Phase-2 Hall-of-Fame breadth veto (sec 16) ────────────────────────────
    ap.add_argument("--league-clones", nargs="+", default=None,
                    help="league P1: behaviour-cloned HUMAN opponent checkpoints (build_clone: nemesis / "
                         "archetype clones), drawn uniformly for --clone-frac of the games. CKPT@TEAM[+TEAM] "
                         "(2026-10-05) PINS that opponent to those teams (e.g. a frozen target on the served team); "
                         "a clone with a pair sidecar plays with its own picker")
    ap.add_argument("--clone-frac", type=float, default=0.3,
                    help="share of games vs --league-clones (ignored without clones; default 0.3 = "
                         "the design's archetype 30 %%; the nemesis counts as a human-style clone)")
    ap.add_argument("--clone-own-teams", action=argparse.BooleanOptionalAction, default=True,
                    help="an ARCHETYPE clone plays teams of its own archetype from the training pool (the "
                         "team carries most of its style); --no-clone-own-teams = the pairing's team")
    ap.add_argument("--hof", action=argparse.BooleanOptionalAction, default=True,
                    help="Phase-2 HoF breadth veto: on a PROMOTE, ALSO require the candidate to "
                         "not-LOSE to its last --hof-champions PAST champions (catches lineage "
                         "cycling — beats the current champion but loses to an older one). "
                         "--no-hof = promote on the mirror bar alone.")
    ap.add_argument("--hof-champions", type=int, default=HoFConfig().n_champions,
                    help="how many PAST champions the candidate must not-lose to (default 5; "
                         "excludes the current champion the mirror already tests; cap ~8 for FWER)")
    ap.add_argument("--hof-games", type=int, default=HoFConfig().games_per_snapshot,
                    help="battles vs EACH past-champion suspect (default 60; the P2.1 floor)")
    ap.add_argument("--hof-override", action="store_true",
                    help="operator escape: let HoF-rejected promotes THROUGH (still evaluated + "
                         "logged loud) to release a frozen lineage-cycle standoff")
    ap.add_argument("--no-server", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    from v_dance import formats as _formats
    ap.add_argument("--format", default=None, dest="battle_format",
                    help="Champions-doubles format id to self-play (default: active = "
                         f"{_formats.DEFAULT_FORMAT}). e.g. gen9championsvgc2026regma for M-A "
                         "backwards-compat. SPAWN-SAFE: propagated to mp workers via env.")
    # --config (if given) is loaded BEFORE the final parse so its `generation` section
    # becomes the defaults (explicit CLI flags still override); the ppo/train/gate sections
    # are stashed and threaded into the configs (see _attach below).
    _pre, _ = ap.parse_known_args()
    _run_cfg = _load_run_config(_pre.config, {a.dest for a in ap._actions}) if _pre.config else {}
    if _run_cfg.get("generation"):
        ap.set_defaults(**_run_cfg["generation"])
    args = ap.parse_args()
    if _run_cfg:
        print(f"[gen] loaded --config {_pre.config}: sections "
              f"{sorted(k for k in _run_cfg if not k.startswith('_') and k != 'comment')}")

    if args.dump_config is not None:
        import json as _json
        _text = _json.dumps(_default_run_config(ap), indent=2)
        if args.dump_config:                          # a PATH was given -> write it
            Path(args.dump_config).write_text(_text, encoding="utf-8")
            print(f"[gen] wrote default run-config to {args.dump_config}")
        else:                                         # bare --dump-config -> stdout (clean JSON)
            print(_text)
        raise SystemExit(0)

    # Select the format for THIS process AND its mp children (env-inherited) BEFORE
    # any server starts or workers spawn.
    if args.battle_format:
        if not _formats.is_champions_doubles(args.battle_format):
            raise SystemExit(f"--format {args.battle_format!r} is not a Champions-doubles id "
                             f"(known: {_formats.known_formats()})")
        _formats.set_active_format(args.battle_format)
        import v_dance.play.run_local_battle as _R
        _R.BATTLE_FORMAT = _formats.DEFAULT_FORMAT
        print(f"[generation] active battle format: {_formats.DEFAULT_FORMAT}")

    def _attach(a):                                   # thread the non-generation --config sections
        a.run_cfg_ppo = _run_cfg.get("ppo")
        a.run_cfg_train = _run_cfg.get("train")
        a.run_cfg_gate = _run_cfg.get("gate")
        return a

    if args.dry_run:
        _dry_run(args.generations, args.seed)
    elif args.wizard:
        _launch_live(_attach(_wizard(ap)))
    elif args.live or args.config:                     # --config implies a live run
        _launch_live(_attach(args))
    elif len(sys.argv) == 1 and sys.stdin.isatty():
        _launch_live(_attach(_wizard(ap)))          # bare `python -m …generation` in a terminal -> wizard
    else:
        ap.print_help()

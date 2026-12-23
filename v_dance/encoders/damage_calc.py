"""The official Smogon damage calculator for the encoder's damage inputs (general-strength plan B2,
``docs/general_strength_plan_2026-10-04.md``).

``tools/damage_calc/sidecar.js`` runs ``@smogon/calc`` — the engine the Showdex extension uses, with the Champions
format built in (the calculator's generation 0) — in ONE Node process per Python process, started on the first query
and stopped at exit. Queries travel in batches over JSON lines (the sidecar's header documents the query shape); every
answer is cached here under the query's canonical JSON, which is also the sidecar's own cache key.

Nothing here may fail a battle: no Node, the package not installed (``npm ci`` in ``tools/damage_calc``), a crash, a
timeout or an unknown species all answer ``None`` for the queries concerned, the caller keeps its hand-written band,
and every such miss is COUNTED in ``stats()`` — a silent fallback would make two different calculators look like one.

    calc = get_damage_calc()          # None when it cannot run here (or VD_DAMAGE_CALC=0)
    if calc is not None:
        bands = calc.bands([{"a": {...}, "d": {...}, "move": "rockslide", "f": {"weather": "SANDSTORM"}}])
"""
from __future__ import annotations

import atexit
import collections
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parents[2]
CALC_DIR = _REPO / "tools" / "damage_calc"
SIDECAR = CALC_DIR / "sidecar.js"
PACKAGE = CALC_DIR / "node_modules" / "@smogon" / "calc" / "package.json"
# the order of run_local_battle._find_node (which exits the process when nothing is found — this must not)
_NODE_CANDIDATES = (
    _REPO / ".venv" / "node" / "node.exe",
    _REPO / ".venv" / "node" / "node",
    _REPO / ".venv" / "bin" / "node",
)
Raw = Tuple[int, int, int, int]       # (min damage, max damage, defender current HP, defender max HP)


def pinned_version() -> Optional[str]:
    """The @smogon/calc version tools/damage_calc/package.json pins (no process started) — part of the training
    cache key when the encoders use the calculator (training/encoded_cache.folder_fingerprint)."""
    try:
        deps = json.loads((CALC_DIR / "package.json").read_text(encoding="utf-8")).get("dependencies") or {}
        return deps.get("@smogon/calc")
    except (OSError, ValueError):
        return None


def find_node() -> Optional[str]:
    """``VD_DAMAGE_CALC_NODE``, else the project's own Node, else the system's; None when there is none."""
    env = os.environ.get("VD_DAMAGE_CALC_NODE", "").strip()
    if env:
        return env if Path(env).exists() else None
    for c in _NODE_CANDIDATES:
        if c.exists():
            return str(c)
    return shutil.which("node")


def query_key(q: dict) -> str:
    """The canonical JSON of one query — the cache key on both sides of the pipe."""
    return json.dumps(q, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def band(raw: Optional[Raw]) -> Optional[Tuple[float, float]]:
    """(min, max) damage as a fraction of the defender's CURRENT HP, clamped to [0, 1] — the semantics of the
    hand-written ``battle_mechanics._damage_band``; (0, 0) for a fainted defender; None stays None."""
    if raw is None:
        return None
    lo, hi, cur, _ = raw
    if cur <= 0:
        return 0.0, 0.0
    return min(1.0, max(0.0, lo / cur)), min(1.0, max(0.0, hi / cur))


class DamageCalc:
    """One sidecar process + an LRU answer cache. ``cmd`` overrides the command (tests use a fake sidecar);
    by default it is ``[node, tools/damage_calc/sidecar.js]`` and is unset when Node, the sidecar or the installed
    package is missing (``installed`` False → every query answers None, counted)."""

    def __init__(self, cmd: Optional[Sequence[str]] = None, *, cwd=None, timeout_s: float = 10.0,
                 start_timeout_s: float = 30.0, max_failures: int = 3, cache_size: int = 200_000):
        if cmd is None:
            node = find_node()
            ok = bool(node) and SIDECAR.exists() and PACKAGE.exists()
            cmd = [node, str(SIDECAR)] if ok else None
            cwd = cwd or CALC_DIR
        self._cmd = [str(c) for c in cmd] if cmd else None
        self._cwd = str(cwd) if cwd else None
        self.timeout_s = float(timeout_s)
        self.start_timeout_s = float(start_timeout_s)
        self.max_failures = int(max_failures)
        self._cache: "collections.OrderedDict[str, Raw]" = collections.OrderedDict()
        self._cache_size = int(cache_size)
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._out: Optional[queue.Queue] = None
        self._err_tail: "collections.deque[str]" = collections.deque(maxlen=50)
        self._next_id = 0
        self._failures = 0                    # consecutive start failures / timeouts / crashes
        self.version: Optional[str] = None    # the calculator version the sidecar reported
        self.counts = collections.Counter()   # queries · cache_hits · calls · answered · query_errors · fallbacks ·
        #                                       timeouts · crashes · starts · start_failures · disabled_queries
        self.first_error: Optional[str] = None

    # ── state ─────────────────────────────────────────────────────────────────────────────────────────────────
    @property
    def installed(self) -> bool:
        return self._cmd is not None

    @property
    def disabled(self) -> bool:
        return self._cmd is None or self._failures >= self.max_failures

    def stats(self) -> dict:
        s = dict(self.counts)
        s.update(cache=len(self._cache), disabled=self.disabled, installed=self.installed, version=self.version,
                 first_error=self.first_error, stderr_tail=list(self._err_tail)[-5:])
        return s

    # ── the process ───────────────────────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _pump(stream, sink, eof=False) -> None:
        try:
            for line in stream:
                sink(line)
        except (OSError, ValueError):
            pass
        if eof:
            sink(None)                        # the process closed stdout = it exited: wake the reader at once

    def _start(self) -> bool:
        self.counts["starts"] += 1
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        try:
            self._proc = subprocess.Popen(
                self._cmd, cwd=self._cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=flags)
        except OSError as exc:
            self._note_failure("start_failures", f"cannot start the sidecar: {exc}")
            return False
        self._out = queue.Queue()
        out = self._out
        threading.Thread(target=self._pump, args=(self._proc.stdout, out.put, True), daemon=True).start()
        threading.Thread(target=self._pump, args=(self._proc.stderr, lambda ln: self._err_tail.append(ln.rstrip())),
                         daemon=True).start()
        ready = self._read_json(self.start_timeout_s)
        if not (isinstance(ready, dict) and ready.get("ready")):
            self._kill(force=True)
            self._note_failure("start_failures", f"the sidecar did not report ready ({ready!r})")
            return False
        self.version = ready.get("calc")
        return True

    def _read_json(self, timeout: float):
        """The next stdout line as JSON; 'timeout' / 'eof' strings on failure (EOF = the process died)."""
        try:
            line = self._out.get(timeout=timeout)
        except queue.Empty:
            return "timeout"
        if line is None or line == "":
            return "eof"
        try:
            return json.loads(line)
        except ValueError:
            return {"bad_line": line[:200]}

    def _kill(self, force: bool = False) -> None:
        """Stop the process: close its stdin (the sidecar exits on EOF) and wait briefly, or kill it outright
        (``force`` — a hung sidecar never reads its stdin again)."""
        p, self._proc = self._proc, None
        if p is None:
            return
        try:
            if p.stdin:
                p.stdin.close()
        except OSError:
            pass
        if not force:
            try:
                p.wait(timeout=2)
                return
            except subprocess.TimeoutExpired:
                pass
        p.kill()
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass

    def _note_failure(self, what: str, msg: str) -> None:
        self.counts[what] += 1
        self._failures += 1
        if self.first_error is None:
            self.first_error = msg

    def close(self) -> None:
        with self._lock:
            self._kill()

    # ── queries ───────────────────────────────────────────────────────────────────────────────────────────────
    def _ask(self, qs: List[dict]) -> List[Optional[Raw]]:
        """Send one batch (the caller holds the lock); None per query on any failure."""
        if self._proc is None or self._proc.poll() is not None:
            self._kill()
            if not self._start():
                return [None] * len(qs)
        self._next_id += 1
        rid = self._next_id
        line = json.dumps({"id": rid, "q": qs}, separators=(",", ":"), ensure_ascii=False)
        try:
            self._proc.stdin.write(line + "\n")
            self._proc.stdin.flush()
        except (OSError, ValueError) as exc:
            self._kill()
            self._note_failure("crashes", f"the sidecar pipe broke: {exc}")
            return [None] * len(qs)
        self.counts["calls"] += 1
        while True:
            msg = self._read_json(self.timeout_s)
            if msg == "timeout":
                self._kill(force=True)
                self._note_failure("timeouts", f"no answer within {self.timeout_s:.0f} s")
                return [None] * len(qs)
            if msg == "eof":
                self._kill(force=True)
                self._note_failure("crashes", "the sidecar exited: " + " | ".join(list(self._err_tail)[-3:]))
                return [None] * len(qs)
            if isinstance(msg, dict) and msg.get("id") == rid:
                break                         # a stale line from an earlier (timed-out) batch is skipped
        self._failures = 0
        res = msg.get("r") or []
        if msg.get("err"):
            self.counts["query_errors"] += int(msg["err"])
            if self.first_error is None and msg.get("first_err"):
                self.first_error = str(msg["first_err"])
        out: List[Optional[Raw]] = []
        for i in range(len(qs)):
            r = res[i] if i < len(res) else None
            out.append(tuple(int(x) for x in r) if isinstance(r, list) and len(r) == 4 else None)
        return out

    def query(self, queries: Sequence[dict]) -> List[Optional[Raw]]:
        """Raw answers (min, max, current HP, max HP) in the order asked; None where the calculator could not
        answer (counted as a fallback). Thread-safe: one batch at a time per process."""
        keyed = [(i, query_key(q), q) for i, q in enumerate(queries)]
        with self._lock:
            n = len(keyed)
            self.counts["queries"] += n
            out: List[Optional[Raw]] = [None] * n
            todo: List[Tuple[int, str, dict]] = []
            for i, k, q in keyed:
                hit = self._cache.get(k)
                if hit is not None:
                    self._cache.move_to_end(k)
                    out[i] = hit
                    self.counts["cache_hits"] += 1
                else:
                    todo.append((i, k, q))
            if todo:
                if self.disabled:
                    self.counts["disabled_queries"] += len(todo)
                else:
                    uniq = {}
                    for _, k, q in todo:
                        uniq.setdefault(k, q)
                    keys = list(uniq)
                    got = dict(zip(keys, self._ask([uniq[k] for k in keys])))
                    for i, k, _ in todo:
                        out[i] = got.get(k)
                    for k, a in got.items():
                        if a is not None:
                            self._cache[k] = a
                    while len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
            answered = sum(1 for o in out if o is not None)
            self.counts["answered"] += answered
            self.counts["fallbacks"] += n - answered
            return out

    def bands(self, queries: Sequence[dict]) -> List[Optional[Tuple[float, float]]]:
        """``query`` as (min, max) fractions of the defender's current HP, clamped to [0, 1]."""
        return [band(r) for r in self.query(queries)]

    def cached(self, q: dict) -> Optional[Raw]:
        """The cached answer to ONE query, or None — a lookup only: it never starts the sidecar or asks it (the
        encoders' first pass; see ``calc_bridge.encode_with_calc``)."""
        k = query_key(q)
        with self._lock:
            hit = self._cache.get(k)
            if hit is not None:
                self._cache.move_to_end(k)
                self.counts["cache_hits"] += 1
            return hit


_SINGLETON: Optional[DamageCalc] = None
_SINGLETON_LOCK = threading.Lock()


def get_damage_calc() -> Optional[DamageCalc]:
    """This process's calculator, or None when it cannot run here: ``VD_DAMAGE_CALC=0``, no Node, or the sidecar /
    the npm package missing. The process starts on the first query and stops at exit."""
    global _SINGLETON
    if os.environ.get("VD_DAMAGE_CALC", "1").strip().lower() in ("0", "off", "false", "no"):
        return None
    with _SINGLETON_LOCK:
        if _SINGLETON is None:
            calc = DamageCalc()
            if not calc.installed:
                return None
            _SINGLETON = calc
            atexit.register(calc.close)
        return _SINGLETON


def _reset_for_tests() -> None:
    global _SINGLETON
    with _SINGLETON_LOCK:
        if _SINGLETON is not None:
            _SINGLETON.close()
        _SINGLETON = None

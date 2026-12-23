"""Online browser play — the AI battles on the REAL Showdown site under YOUR control.

Design: docs/online_browser_play_design.md. The play_vs_human_browser transport pointed at
play.pokemonshowdown.com: a Playwright tab logs into the ``.env`` account, YOU find the matches
(ladder Battle! / challenges — incoming challenges in our format are AUTO-ACCEPTED), and the AI
plays every battle room that opens via the connection-less ``BattleHost`` (frames in → /choose
back into the tab). Closed team sheets; every finished game appends a bench-JSONL row.

  python -m v_dance.online.bot --dry-run     # connect+login+teams, NO battles
  python -m v_dance.online.bot               # the real thing (Ctrl-C to stop)

.env keys: PS_USERNAME/PS_PASSWORD (login), PS_CLIENT_URL, PS_AVATAR, VDANCE_BATTLE_FORMAT
(exported BEFORE v_dance imports so the whole stack runs that format), VD_BATTLE_CKPT/VD_TP_CKPT/
VD_DEFAULT_TEAM (deploy defaults; --ckpt/--tp-ckpt/--ai-team override), VD_SERVE_TAU/VD_SERVE_TOP_P
(N2b serve sampling; 0/unset = argmax, byte-identical). Password never printed.

2026-10-02 (USER): a SECOND ladder account — ``--account 2`` logs in with PS2_USERNAME / PS2_PASSWORD
(PS2_AVATAR; PS_USERNAME_2 … also accepted), serves its panel on 8787+, keeps its own bandit state and may have its own bandit config;
both processes share the box's search budget (Showdown's prep cap is per IP). See online/accounts.py.

  python -m v_dance.online.bot --account 2   # the second account, next to a running account 1
"""
from __future__ import annotations

import os
from typing import Optional
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def _load_env(path: Path = _REPO / ".env") -> dict:
    env: dict = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                env[k.strip()] = v.strip()
    return env


_ENV = _load_env()
# ⚠ Deliberate pre-import side effect: formats.py resolves DEFAULT_FORMAT from the
# VDANCE_BATTLE_FORMAT env var AT IMPORT, and every play module binds it from there — so the
# .env override must land in os.environ before any v_dance.play import (same spawn-safe pattern
# formats.py documents for mp workers).
if _ENV.get("VDANCE_BATTLE_FORMAT"):
    os.environ.setdefault("VDANCE_BATTLE_FORMAT", _ENV["VDANCE_BATTLE_FORMAT"])
# N2b serve sampling + era-4 TP near-tie + 2b pair-decode kill switch: model_io/BattleHost
# read these from os.environ, so a .env entry must be exported too (setdefault → a real
# environment variable still wins).
for _k in ("VD_SERVE_TAU", "VD_SERVE_TOP_P", "VD_TP_TIE_EPS", "VD_PAIR_DECODE",
           "VD_FUTILITY_MASK",
           # 2026-09-01 link watchdog knobs (LinkWatch): probe-after / dead-after seconds + kill switch
           "VD_LINK_PROBE_S", "VD_LINK_DEAD_S", "VD_LINK_RECONNECT",
           # 2026-09-01 serve-side bandit (era-5 W0) + the site's official-rating poll
           "VD_BANDIT", "VD_BANDIT_CONFIG", "VD_SITE_POLL",
           # 2026-09-02 serve-mode pin at launch (arm name = frozen; explore/0 = clear; unset = keep)
           "VD_BANDIT_PIN",
           # 2026-09-02 ladder lanes: rated games at once at launch (1..5)
           "VD_LADDER_LANES",
           # 2026-09-02 W3b-0: record ladder games as RL trajectories (default ON; 0 = off)
           "VD_LADDER_RECORD",
           # 2026-09-02 (USER): battle-timer mode at launch (1 = /timer on at every game's first frame)
           "VD_TIMER_IMMEDIATE",
           # 2026-09-03 (USER): open team sheets at launch (1 = accept the server's team-preview offer)
           "VD_OTS_ACCEPT"):
    if _ENV.get(_k):
        os.environ.setdefault(_k, _ENV[_k])


def _timer_immediate_env() -> bool:
    """Launch default for the battle-timer MODE (USER 2026-09-02): ``VD_TIMER_IMMEDIATE=1`` → /timer on
    at the FIRST frame of every game (team preview included); unset / 0 → the per-room grace (the
    consumer's ``_OPP_TIMER_S`` of opponent silence after our decision). Runtime toggle in the panel."""
    return str(os.environ.get("VD_TIMER_IMMEDIATE") or _ENV.get("VD_TIMER_IMMEDIATE") or "0").strip() == "1"


def _timer_banner(immediate: bool, grace_s: float) -> str:
    """The launch echo for the timer mode (verify-flag-uptake rule: every launch knob echoes)."""
    if immediate:
        return ("[online] battle timer: IMMEDIATE — /timer on at the first frame of every game "
                "(VD_TIMER_IMMEDIATE=1; toggle live in the panel / Mission Control)")
    return (f"[online] battle timer: GRACE — /timer on once our decision sat unanswered {grace_s:.0f}s, "
            f"judged per room, ladder games only — never in a private match (VD_TIMER_IMMEDIATE=1 = at the first "
            f"frame; toggle live in the panel)")


def _ots_accept_env() -> bool:
    """Launch default for OPEN TEAM SHEETS (USER 2026-09-03): ``VD_OTS_ACCEPT=1`` → the consumer answers the
    server's team-preview offer with /acceptopenteamsheets; unset / 0 → reject (closed sheets, the old
    behaviour). Runtime toggle in the panel / Mission Control."""
    return str(os.environ.get("VD_OTS_ACCEPT") or _ENV.get("VD_OTS_ACCEPT") or "0").strip() == "1"


def _ots_banner(accept: bool) -> str:
    """The launch echo for the open-team-sheet mode (verify-flag-uptake rule: every launch knob echoes)."""
    if accept:
        return ("[online] open team sheets: ACCEPT — when the opponent accepts too, their sheet is stamped into "
                "the battle net's opponent view (VD_OTS_ACCEPT=1; toggle live in the panel / Mission Control)")
    return ("[online] open team sheets: REJECT — closed sheets (VD_OTS_ACCEPT=1 = accept the offer; toggle live "
            "in the panel / Mission Control)")


def _int_env(key: str, default: int) -> int:
    try:
        return int(str(os.environ.get(key) or _ENV.get(key) or default).strip())
    except (TypeError, ValueError):
        return default

import argparse                                    # noqa: E402
import asyncio                                     # noqa: E402
import json                                        # noqa: E402
import logging                                     # noqa: E402
import re                                          # noqa: E402
import sys                                         # noqa: E402
import time                                        # noqa: E402
from collections import deque                    # noqa: E402
from urllib.parse import urlsplit                 # noqa: E402

import v_dance                                     # noqa: F401,E402  (Selector policy for POKE_LOOP)
import v_dance.online.play_vs_human_browser as _pvhb  # noqa: E402  (the reused local transport)
from v_dance.online.browser.battle_host import BattleHost          # noqa: E402
from v_dance.online import accounts as _ACC                        # noqa: E402  (2026-10-02 two accounts)
from v_dance.online.accounts import append_jsonl                   # noqa: E402
from v_dance.play.model_io import DEFAULT_BC_CHECKPOINT, DEFAULT_TP_CHECKPOINT  # noqa: E402
from v_dance.online.play_vs_human_browser import (                 # noqa: E402
    _ai_consumer, _default_format, _load_pool, _use_proactor_loop,
)
from v_dance.play.run_local_battle import BATTLE_FORMAT          # noqa: E402

BENCH_DIR = _REPO / "artifacts" / "human_benchmark"
BENCH_LOG = BENCH_DIR / "human_bench.jsonl"
# 2026-07-10 (USER): artifacts/logs = THE home for all future logs (see artifacts/README.md).
# The online session logger writes online_<session>.log there — per-game detail lines + rating
# updates as they happen, and on exit the era benchmark report + an observed-meta refresh, so
# the grind-to-plateau loop needs no manual report commands.
LOG_DIR = _REPO / "artifacts" / "logs"
# 2026-09-02 (USER): the panel's matchup tables seed from the opponent dossiers
from v_dance.play.opponent_dossier import DOSSIER_DIR as _DOSSIER_DIR   # noqa: E402


def _panel_belief():
    """The served Pikalytics belief (the encoder's singleton) for the matchup tables' item /
    ability defaults; None when unavailable (the rows then read '—')."""
    try:
        from v_dance.play.vgc_base import _default_belief
        return _default_belief()
    except Exception:
        return None


def _slog(path: Path, text: str) -> None:
    """Append one line to the session log, crash-safe; logging must never break play."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(text.rstrip("\n") + "\n")
    except Exception:
        pass

# 2026-07-10 (USER): default client settings, applied EVERY launch — the Playwright context is
# fresh so saved prefs never persist. Pref keys + live side-effects verified against the served
# client source (js/oldclient/client-topbar.js OptionsPopup + storage.js Storage.prefs): theme
# needs the html.dark class toggle, onepanel needs app.updateLayout(), sprite prefs need
# Dex.loadSpriteData — the same calls the popup's own change handlers make, so no page reload.
# (Block PMs/Challenges + Language are SERVER-side app.user.updateSetting settings whose defaults
# already match the wanted state — intentionally not touched.)
_CLIENT_PREFS_JS = (
    "(prefs) => {"
    "  for (const k in prefs) Storage.prefs(k, prefs[k]);"
    "  let th = prefs.theme;"
    "  if (th === 'system') th = (window.matchMedia && matchMedia('(prefers-color-scheme: dark)').matches) ? 'dark' : 'light';"
    "  if (prefs.theme) $('html').toggleClass('dark', th === 'dark');"
    "  if ('onepanel' in prefs) { app.singlePanelMode = !!prefs.onepanel; app.updateLayout(); }"
    "  if (window.Dex && Dex.loadSpriteData) Dex.loadSpriteData((prefs.noanim || prefs.bwgfx) ? 'bw' : 'xy');"
    "  return Object.keys(prefs).length; }"
)


# Same team-import JS as the local _setup_client (see its ⚠ packTeam/capacity:6 comments —
# verified live in scratch/archive/browser/browser_team_import_probe.py / browser_capacity_probe.py).
_IMPORT_TEAMS_JS = (
    "(args) => { const [fmt, pastes] = args; const failed = [];"
    "  for (const [nm, paste] of pastes) {"
    "    if (Storage.teams.some(t => t.name === nm && t.format === fmt)) continue;"  # re-runs: no dupes
    "    const sets = Storage.importTeam(paste);"
    "    if (!sets || !sets.length) { failed.push(nm); continue; }"
    "    Storage.teams.push({ name: nm, format: fmt, folder: '', capacity: 6, team: Storage.packTeam(sets) }); }"
    "  Storage.saveTeams && Storage.saveTeams(); return failed; }"
)


def _sockjs_unwrap(payload: str) -> list:
    """play.pokemonshowdown.com (psim.us) delivers protocol messages SockJS-framed: ``o`` (open),
    ``h`` (heartbeat), ``c[…]`` (close) and ``a["msg", …]`` — each msg a JSON string holding the
    raw ``|``-protocol text (newlines escaped). The LOCAL server's endpoint delivers BARE protocol
    text, which is why the local harness never needed this — online, nothing parsed until 2026-07-09
    (no auto-accept, no teampreview: every frame silently missed the ``>battle``/challenge branches).
    Unwrap ``a`` frames into their messages, drop control frames, pass bare frames through."""
    if not payload:
        return []
    if payload.startswith("a["):
        try:
            return [m for m in json.loads(payload[1:]) if isinstance(m, str)]
        except Exception:
            return [payload]                       # not actually SockJS → pass through untouched
    if payload in ("o", "h") or payload.startswith("c["):
        return []
    return [payload]


def _is_showdown_socket(url) -> bool:
    """2026-10-04 (USER: "5 reconnects within 3 minutes"): the client page carries ad / tracker iframes that open
    their OWN websockets (``wss://transparency.peer-39.com/…``, ``api.b2c.com``), and Playwright's
    ``page.on("websocket")`` reports those too. LinkWatch adopted every new socket as THE link, so an ad socket's
    routine close read as a dropped link → a page reload. In the logs since 09-29, all 89 "websocket CLOSED" lines
    came right after a non-Showdown socket opened, every session without one had 0, and the page's own close
    recorder never saw the Showdown socket close ("no hook data"). Only the client's socket is the link: SockJS
    ``…/showdown/<server>/<session>/websocket`` (psim.us online, ``ws://localhost:8000/showdown/…`` locally). An
    unknown URL counts as Showdown (the old behaviour)."""
    u = str(url or "")
    if not u:
        return True
    try:
        path = urlsplit(u).path
    except ValueError:
        return False
    return path == "/showdown" or path.startswith("/showdown/")


def _wire_socket(ws, link, on_frame, on_sent) -> bool:
    """``page.on("websocket")``: attach the transport handlers to the Showdown client's socket. An ad / tracker
    socket (2026-10-04) gets NONE — its close is not a link drop, its frames never reach the feed or the raw-frame
    clock (they would hide a silent Showdown socket from the probe). True when the socket was wired."""
    if not link.on_ws_open(ws):
        return False
    ws.on("framereceived", on_frame)
    ws.on("close", link.on_ws_close)       # a server/network close → reconnect within ~1 s
    ws.on("socketerror", link.on_ws_error)
    # outgoing: the USER's avatar picks send `/avatar <x>` — the only reliable
    # signal (the server sends no updateuser on avatar changes; see the sync's doc).
    ws.on("framesent", on_sent)
    return True


# 2026-10-02 (two accounts): the .env key this process's avatar lives under — PS_AVATAR for account 1,
# PS_AVATAR_<N> for account N (accounts.Account.avatar_key; set in main()).
_AVATAR_KEY = "PS_AVATAR"
# the userid every bench row of this process is stamped with (main(); None = unstamped, as before)
_ACCOUNT_ID = None
# every ladder account configured in .env (main()) — a game against one of them is a self-match
_OWN_ACCOUNTS: set = set()


def _write_avatar(avatar: str, env_path: Path = _REPO / ".env", key: Optional[str] = None) -> None:
    """Persist an avatar choice to ``.env`` PS_AVATAR (no-op when unchanged). Atomic write
    (temp + replace): .env holds credentials, a torn write is never acceptable."""
    key = key or _AVATAR_KEY
    avatar = (avatar or "").strip()
    if not avatar or avatar == (_ENV.get(key) or "").strip():
        return
    lines = env_path.read_text(encoding="utf-8").splitlines()
    for i, ln in enumerate(lines):
        if ln.split("=", 1)[0].strip() == key:
            lines[i] = f"{key}={avatar}"
            break
    else:
        lines.append(f"{key}={avatar}")
    tmp = env_path.with_name(env_path.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, env_path)
    _ENV[key] = avatar
    print(f"[online] avatar changed in the browser → saved to .env ({key}={avatar})")


_AVATAR_CMD = "/avatar "


def _sync_avatar_from_send(payload: str, env_path: Path = _REPO / ".env") -> None:
    """Persist browser-side avatar picks by watching the OUTGOING frames (2026-07-10 v2): the
    client sends ``room|/avatar <x>`` when the USER picks an avatar in the UI. v1 watched the
    incoming ``|updateuser|`` — but the server only sends that on LOGIN/RENAME, never on an
    avatar change, so real picks were never saved and the next session's startup ``/avatar``
    (from the stale .env) snapped the avatar back — the observed "refuses to save, defaults
    back to 2". The harness's own startup send passes through here too = a same-value no-op.
    Client→server frames arrive JSON-array-wrapped (``["msg", …]``) or bare."""
    try:
        if _AVATAR_CMD not in payload:
            return
        msgs = [payload]
        if payload.startswith("["):
            try:
                msgs = [m for m in json.loads(payload) if isinstance(m, str)]
            except Exception:
                msgs = [payload]
        for m in msgs:
            text = m.split("|", 1)[1] if "|" in m else m   # strip the room prefix
            if text.startswith(_AVATAR_CMD):
                _write_avatar(text[len(_AVATAR_CMD):], env_path)
                return
    except Exception as exc:                       # a sync failure must never break play
        print(f"[online] avatar .env sync failed (non-fatal): {exc!r}")


async def _site_sync_loop(username: str, fmt: str, ctrl_ref: dict, log, period_s: float) -> None:
    """Poll the official ladder numbers (v_dance/online/site_rating.py) — the truth the chained panel rating drifts
    from whenever a rating exchange is missed. Appends a ``site_rating`` bench row when they change; never raises."""
    from v_dance.online import site_rating as _SR
    last, prev_gap = None, 0.0
    while True:
        try:
            site = await asyncio.to_thread(_SR.fetch, username, fmt)
        except Exception as exc:                       # the sync must never touch play
            site = None
            log(f"[online] site rating sync failed (non-fatal): {exc!r}")
        if site and site != last:
            c = ctrl_ref.get("c")
            panel = getattr(c, "last_rating", None) if c is not None else None
            row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "type": "site_rating",
                   "format": fmt, **site, "panel_rating": panel}
            if _ACCOUNT_ID:
                row["account"] = _ACCOUNT_ID       # 2026-10-02: whose site numbers (two accounts)
            try:
                append_jsonl(BENCH_LOG, row)
            except OSError as exc:
                log(f"[online] site rating row not written (non-fatal): {exc!r}")
            gap = abs(site["elo"] - panel) if panel is not None else 0.0
            log(_SR.drift_line(site, panel, persistent=prev_gap > 5))
            last, prev_gap = site, gap
        await asyncio.sleep(period_s)


async def _login(page, username: str, password: str, manual: bool = True) -> bool:
    """Log the tab into the registered account. Scripted via the client's own rename flow (the
    challstr/assertion dance is the client's job); on any failure fall back to MANUAL login —
    print instructions and wait until the tab is named as ``username``. Never raises on UI drift.
    2026-10-06: ``manual=False`` = the scripted attempt only (``_connect_and_login`` retries first)."""
    named_js = ("(u) => window.app && app.user && app.user.get('named') && "
                "app.user.get('name').toLowerCase().replace(/[^a-z0-9]/g,'') === u")
    uid = "".join(c for c in username.lower() if c.isalnum())
    try:
        # app.user.rename triggers the challstr flow; a registered name pops the password form.
        await page.evaluate("(n) => app.user.rename(n)", username)
        await page.fill("input[name=password]", password, timeout=8000)
        await page.click("button[type=submit]", timeout=4000)
        await page.wait_for_function(named_js, arg=uid, timeout=15000)
        print(f"[online] logged in as {username}")
        return True
    except Exception as exc:
        if not manual:
            print(f"[online] scripted login failed ({type(exc).__name__})")
            return False
        print(f"[online] scripted login failed ({type(exc).__name__}) — log in MANUALLY in the "
              f"browser window (Choose name → {username} → password). Waiting …")
        try:
            await page.wait_for_function(named_js, arg=uid, timeout=300000)
            print(f"[online] logged in as {username} (manual)")
            return True
        except Exception:
            return False


_LINK_NAMED_JS = ("(u) => !!(window.app && app.user && app.user.get('named') && "
                  "app.user.get('name').toLowerCase().replace(/[^a-z0-9]/g,'') === u)")
_LINK_STATE_JS = "() => (window.app && app.socket) ? app.socket.readyState : -1"
_LINK_OPEN_JS = "() => !!(window.app && app.socket && app.socket.readyState === 1)"
_LINK_PROBE_JS = "(u) => app.socket.send('|/cmd userdetails ' + u)"
_LINK_REJOIN_JS = "(r) => { if (window.app && app.joinRoom && !app.rooms[r]) app.joinRoom(r, 'battle'); }"
# 2026-10-01: force the server to re-send a battle's FULL log (|init| + history + the live |request|). A /join for a room
# we are already in re-sends nothing, so leave first (raw global commands — no client close/forfeit prompt); a player
# leaving the room keeps the battle (the inactivity timer just keeps running), and the re-join restores it.
_LINK_RESYNC_JS = ("(r) => { if (!window.app || !app.send) return false; app.send('/leave ' + r); "
                   "setTimeout(() => app.send('/join ' + r), 800); return true; }")
# 2026-09-06 (8 socket closes in a day, cause unknown): remember the SockJS close code / reason on the page so the
# reconnect can log WHY the socket closed (1000 = a clean close by the server, 1006 = the network dropped it…).
_LINK_CLOSE_HOOK_JS = ("() => { const s = window.app && app.socket; if (!s) return false; if (s.__vd_hooked) return true; "
                       "s.__vd_hooked = true; const prev = s.onclose; s.onclose = function (e) { try { window.__vd_last_close = "
                       "{ code: e && e.code, reason: e && e.reason, wasClean: e && e.wasClean, t: Date.now() }; } catch (_) {} "
                       "return prev ? prev.apply(this, arguments) : undefined; }; return true; }")
_LINK_LAST_CLOSE_JS = "() => (window.__vd_last_close || null)"
# 2026-09-29 (USER: "record the real close reason"): the app.socket.onclose hook above logged 'no hook data' on every
# close (the client re-creates / re-assigns its socket). This INIT script runs before any page script on every load
# and wraps the browser's own WebSocket, so every socket's close event is recorded: code (1006 = abnormal drop with
# no close frame, 1000/1001 = normal / going away, 3000+ = server-side SockJS / app codes), reason, wasClean, how long
# the socket lived, and whether the tab was hidden or offline at that moment (throttling vs network). The reconnect
# path reads window.__vd_last_close BEFORE its reload (_read_close_detail); window.__vd_closes keeps the last 20.
_WS_CLOSE_TRACE_JS = """(() => {
  const Native = window.WebSocket;
  if (!Native || Native.__vd_wrapped) return;
  function VDWebSocket(...args) {
    const ws = new Native(...args);
    const opened = Date.now();
    ws.addEventListener('close', (e) => {
      try {
        const rec = {code: e.code, reason: e.reason || '', wasClean: e.wasClean, t: new Date().toISOString(),
                     lived_s: Math.round((Date.now() - opened) / 1000), url: String(args[0]).slice(0, 60),
                     hidden: document.visibilityState, online: navigator.onLine};
        window.__vd_last_close = rec;
        (window.__vd_closes = window.__vd_closes || []).push(rec);
        if (window.__vd_closes.length > 20) window.__vd_closes.shift();
      } catch (_) {}
    });
    return ws;
  }
  VDWebSocket.prototype = Native.prototype;
  for (const k of ['CONNECTING', 'OPEN', 'CLOSING', 'CLOSED']) VDWebSocket[k] = Native[k];
  VDWebSocket.__vd_wrapped = true;
  window.WebSocket = VDWebSocket;
})();"""


def stop_when_browser_closes(browser, stop, log) -> None:
    """2026-10-05 (the 09-29 zombie: the USER closed the bot's window, the bot kept retrying every 20 s and held the
    panel port, so every relaunch exited at once): the browser's ``disconnected`` event — the window closed, or
    Chromium died — sets the bot's ``stop`` event, so the consumer ends within ~1 s and the session closes normally
    (bandit state saved, panel stopped, the port freed). A tab crash ("Aw, Snap!") is NOT this: the browser stays
    connected and the watchdog navigates the tab back."""
    def _gone(*_a) -> None:
        if not stop.is_set():
            log("[online] the bot's browser closed — stopping the bot")
            stop.set()
    browser.on("disconnected", _gone)


# ── 2026-10-06 network guards (USER: "make sure these things never happen again") ──────────────────────────────────
# A page load pulls in ~190 ad and tracker connections, enough DNS lookups to hit a resolver's rate limit and take the
# bot offline (ERR_NAME_NOT_RESOLVED). Only Showdown's own hosts load now.
_FIRST_PARTY = ("pokemonshowdown.com", "psim.us")


def third_party_pattern(client_url: str):
    """A URL regex matching every http(s) request to a host that is NOT Showdown's own: pokemonshowdown.com and
    psim.us (and their subdomains), the client's own host, and localhost. ``x.pokemonshowdown.com.evil.com`` and
    ``evilpokemonshowdown.com`` are third-party."""
    ch = (urlsplit(client_url or "").hostname or "").lower()
    names = [rf"(?:[^/:@?#]*\.)?{re.escape(h)}" for h in _FIRST_PARTY]
    if ch and not any(ch == h or ch.endswith("." + h) for h in _FIRST_PARTY):
        names.append(re.escape(ch))
    names += [r"localhost", r"127\.0\.0\.1", r"\[::1\]"]
    return re.compile(rf"^https?://(?!(?:{'|'.join(names)})(?::\d+)?(?:[/?#]|$))", re.IGNORECASE)


async def block_third_party(ctx, client_url: str, log=print) -> dict:
    """Abort every third-party request of the bot's browser context before any lookup or connection is made (the
    page's ads / trackers; WebSockets are not routed — the client's own socket is untouched). Returns the live
    counts {"n", "hosts"} for the session-end line. ``VD_BLOCK_ADS=0`` turns it off (the caller checks)."""
    blocked = {"n": 0, "hosts": {}}

    async def _abort(route):
        host = urlsplit(route.request.url).hostname or "?"
        blocked["n"] += 1
        blocked["hosts"][host] = blocked["hosts"].get(host, 0) + 1
        try:
            await route.abort()
        except Exception:
            pass

    await ctx.route(third_party_pattern(client_url), _abort)
    log("[online] ad / tracker blocking ON — only Showdown's own hosts load (VD_BLOCK_ADS=0 turns it off)")
    return blocked


async def _open_client(page, url: str, *, stop=None, tries: int = 5, sleep=asyncio.sleep, log=print) -> None:
    """Load the client and wait for its socket — RETRYING a transient network fault (10-06 22:43: the first load
    died on ERR_NAME_NOT_RESOLVED three launches in a row) after 5 / 10 / 20 / 30 s instead of crashing. Stops at
    once when the browser is gone (the USER closed the window)."""
    delays = (5, 10, 20, 30)
    for i in range(1, tries + 1):
        if (stop is not None and stop.is_set()) or page.is_closed():
            raise SystemExit("[online] the bot's browser closed before Showdown opened — stopping")
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_function(_LINK_OPEN_JS, timeout=30000)
            if i > 1:
                log(f"[online] connected to Showdown on attempt {i}/{tries}")
            return
        except Exception as exc:
            if i == tries or page.is_closed() or (stop is not None and stop.is_set()):
                raise
            d = delays[min(i - 1, len(delays) - 1)]
            log(f"[online] could not connect to Showdown (attempt {i}/{tries}: "
                f"{str(exc).splitlines()[0][:140]}) — retrying in {d} s")
            await sleep(d)


async def _connect_and_login(page, url: str, username: str, password: str, *, stop=None, tries: int = 3,
                             sleep=asyncio.sleep, log=print) -> bool:
    """Open the client (``_open_client``) and log in. A connection that drops BEFORE the login finishes (10-06
    22:51: the socket errored right after opening and the bot sat waiting for a manual login) is re-opened and the
    scripted login retried, ``tries`` times; only a login that fails on a LIVE connection falls back to the manual
    wait (``_login``)."""
    for attempt in range(1, tries + 1):
        await _open_client(page, url, stop=stop, sleep=sleep, log=log)
        if await _login(page, username, password, manual=False):
            return True
        try:
            live = bool(await page.evaluate(_LINK_OPEN_JS))
        except Exception:
            live = False
        if live or attempt == tries:
            break
        log(f"[online] the connection dropped before the login finished (attempt {attempt}/{tries}) — reconnecting")
    return await _login(page, username, password)


class LinkWatch:
    """Dead-socket detector + auto-reconnect for the online tab (2026-09-01).

    USER report: on long sessions "the server keeps disconnecting the bot" — MID-BATTLE, so a slow
    recovery is a timer loss. Root causes (memory ``ladder-disconnect-diagnosis-2026-09-01``): the
    legacy client only shows a ReconnectPopup (a CLICK reconnects, nothing automatic), and the
    consumer could not tell a dead socket from a slow opponent (no close handler; the SockJS
    heartbeats were dropped before the queue). This watches the RAW frame clock and the socket:

      * ``ws.on("close")`` / readyState != 1  → reconnect on the next idle tick (~1 s). Only the Showdown
        client's own socket counts (``_is_showdown_socket``); the page's ad / tracker sockets are ignored.
      * no raw frame (SockJS ``h`` counts) for ``probe_s`` → send ``/cmd userdetails`` (a reply IS
        a frame); still nothing at ``dead_s`` → half-open socket → reconnect.

    Reconnect = the client's own recovery (a page reload: cookies keep the login, localStorage
    keeps teams/prefs, the server re-lists live games and the room is re-joined), THEN the live
    battle is rebuilt from the server's replayed log — the host FORGETS its battle object first so
    the replay cannot double-count (``BattleHost.forget_battle``; the tag sits in
    ``play_vs_human_browser.REJOINING`` until its live ``|request|`` lands). Worst case ≈ ``dead_s``
    + ~8 s, inside Showdown's disconnect grace. ``VD_LINK_RECONNECT=0`` = detect + log only.
    """

    def __init__(self, *, page, host, username: str, password: str, loop, log,
                 probe_s: float = 15.0, dead_s: float = 25.0, cooldown_s: float = 20.0,
                 reconnect: bool = True, prefs: dict | None = None, ctrl_ref: dict | None = None,
                 now=None, client_url: str | None = None, on_gone=None, avatar=None):
        self.page, self.host = page, host
        # 2026-10-06 (USER: the avatars switched after the one reconnect): a NEW server connection gets the
        # server's default avatar and the reconnect never re-sent ours → ``avatar`` (a string or a zero-arg
        # callable: the CURRENT pick, a mid-session browser change included) is re-sent after every logged-in
        # reconnect, as the startup sends it after the first login.
        self.avatar = avatar
        # 2026-10-05 (09-29 incident: the USER closed the bot's browser, a reload raised TargetClosedError and the
        # watchdog retried every 20 s FOREVER — a zombie holding the panel port): a browser that is GONE is not a
        # link drop. ``on_gone`` (the bot: set its stop event) is called once; nothing reconnects after it.
        self.on_gone = on_gone
        self.gone = False
        self.username, self.password = username, password
        self._uid = "".join(c for c in username.lower() if c.isalnum())
        self.log = log
        self._now = now or (loop.time if loop is not None else time.monotonic)
        # 2026-09-06 (USER: an "Aw, Snap!" page paused the session 38 min): a crashed renderer needs a NAVIGATION,
        # not a reload, and Playwright's page calls may HANG rather than throw → the watchdog also runs as its
        # own task (``start``) instead of only from the consumer's idle branch, and every probe has a timeout.
        self.client_url = client_url
        self.crashed = False
        self.page_crashes = 0
        self._task = None
        # 2026-09-06 (the Rena Valentine game): a rejoin the server refused (|noinit|namerequired| — the join beat
        # the reload's login) is retried every ``rejoin_retry_s`` while the tag still awaits its live |request|,
        # ``rejoin_retries`` times; only then is the room treated as gone (the old, immediate behaviour).
        self.rejoin_retry_s = 8.0
        self.rejoin_retries = 4
        self._last_rejoin_retry_at = -1e9
        self._rejoin_tries: dict = {}
        self.rejoin_retries_sent = 0
        # 2026-10-01: a battle whose frames sit PARKED in the host (no |init| reached it after a rejoin) is resynced:
        # leave + re-join the room so the server re-sends the full log. After ``resync_after_s``, at most
        # ``resync_retries`` times per battle.
        self.resync_after_s = 8.0
        self.resync_retries = 3
        self._resync_tries: dict = {}
        # 2026-09-06 close diagnostics: the socket's URL on open, its close code / reason (page hook), the last frames
        self._loop = loop
        self._recent_frames: deque = deque(maxlen=4)
        self.last_close: dict | None = None
        self.probe_s = max(5.0, float(probe_s))
        self.dead_s = max(self.probe_s + 5.0, float(dead_s))
        self.cooldown_s = float(cooldown_s)
        self.reconnect_enabled = bool(reconnect)
        self.prefs, self.ctrl_ref = prefs, ctrl_ref
        self.ws = None                          # the CURRENT websocket (a stale socket's close is noise)
        self.foreign_sockets = 0                # 2026-10-04: ad / tracker sockets in the page, ignored (never the link)
        self._foreign_hosts: set = set()
        self.last_rx = self._now()              # raw-frame clock (heartbeats included)
        self.closed_at = None                   # set by a close event / failed reconnect → down
        self.probe_sent_at = None
        self.last_reconnect_at = -1e9
        self.reconnects = 0
        self.probes = 0
        self.frames = 0
        self._busy = False
        self._last_off_warn = -1e9

    # ── transport callbacks (Playwright event thread = the bot loop) ─────────
    def on_ws_open(self, ws) -> bool:
        """Adopt the Showdown client's socket as the link; True when adopted. Any other socket in the page (an
        ad / tracker iframe's) is ignored and returns False — the caller attaches no handlers to it."""
        url = str(getattr(ws, "url", "") or "")
        if not _is_showdown_socket(url):
            self.foreign_sockets += 1
            try:
                host = urlsplit(url).netloc or url[:60]
            except ValueError:                  # a malformed URL (the rule already called it foreign)
                host = url[:60]
            if host not in self._foreign_hosts:
                self._foreign_hosts.add(host)
                self.log(f"[online] ignoring a non-Showdown websocket in the page (ad / tracker): {host} — never "
                         f"the link (logged once per host)")
            return False
        self.ws = ws
        self.closed_at = None
        self.last_rx = self._now()
        self.log(f"[online] websocket opened{' (reconnect #%d)' % self.reconnects if self.reconnects else ''}"
                 + (f" — {url[:100]}" if url else ""))
        if self._loop is not None:                      # 2026-09-06: remember the close code / reason on the page
            try:
                self._loop.create_task(self._install_close_hook())
            except Exception:
                pass
        return True

    async def _install_close_hook(self) -> None:
        try:
            await self._eval(_LINK_CLOSE_HOOK_JS)
        except Exception as exc:                        # noqa: BLE001 — diagnostics only
            self.log(f"[online] close-hook install failed (non-fatal): {type(exc).__name__}")

    async def _read_close_detail(self) -> None:
        """Log why the socket closed (the page hook's code / reason) and the last frames seen — BEFORE the reload wipes them."""
        # 2026-09-30: every close still read 'no hook data' although the init-script recorder DOES record the Showdown
        # socket (probe on the real client: code/reason captured). The CDP close reaches us before the page's JS has
        # dispatched its close event → poll briefly for the record instead of reading once.
        d = None
        for _ in range(8):
            try:
                d = await self._eval(_LINK_LAST_CLOSE_JS)
            except Exception as exc:                    # noqa: BLE001
                d = {"error": type(exc).__name__}
                break
            if d:
                break
            await asyncio.sleep(0.25)
        self.last_close = d if isinstance(d, dict) else None
        # a DELIBERATE server close arrives as a SockJS close frame c[code,"reason"] before the socket drops
        sockjs = next((f for f in reversed(self._recent_frames) if str(f).startswith("c[")), None)
        idle = self._now() - self.last_rx if self.last_rx else None
        frames = " | ".join(f.replace("\n", "⏎")[:70] for f in self._recent_frames) or "-"
        self.log(f"[online] socket close detail: {d if d else 'no hook data'}; sockjs close frame: "
                 f"{sockjs or 'none (not a deliberate server close)'}; since the last frame: "
                 f"{'%.1fs' % idle if idle is not None else '?'}; last frames: {frames}")

    def on_raw_frame(self, _payload) -> None:
        self.frames += 1
        self.last_rx = self._now()
        try:
            self._recent_frames.append(str(_payload)[:90])
        except Exception:
            pass

    def on_ws_close(self, ws=None) -> None:
        if ws is not None and not _is_showdown_socket(getattr(ws, "url", "")):
            return                              # 2026-10-04: an ad / tracker socket in the page — never the link
        if ws is not None and self.ws is not None and ws is not self.ws:
            return                              # an OLD socket closing after we already reconnected
        if self.closed_at is None:
            self.closed_at = self._now()
            url = str(getattr(ws, "url", "") or "")
            self.log("[online] websocket CLOSED" + (f" ({url[:100]})" if url else "")
                     + " — reconnect pending (the client only shows a popup)")

    def on_ws_error(self, err=None) -> None:
        self.log(f"[online] websocket error: {str(err)[:120]}")

    def on_page_crash(self, *_a) -> None:
        """Playwright's ``page.on("crash")`` — Chromium's renderer died (the "Aw, Snap!" tab). Every page call
        throws or hangs from here on; only a navigation revives the tab (``_reconnect`` uses ``page.goto``)."""
        self.page_crashes += 1
        self.crashed = True
        if self.closed_at is None:
            self.closed_at = self._now()
        self.log(f"[online] PAGE CRASHED (Chromium 'Aw, Snap!' — the tab's renderer died; #{self.page_crashes}) "
                 "— navigating back to the client on the next tick")

    async def _eval(self, js: str, arg=None):
        """A page call with the hard timeout (a crashed renderer once made page.evaluate hang for 38 min)."""
        return await asyncio.wait_for(self.page.evaluate(js, arg), timeout=_pvhb.PAGE_CALL_TIMEOUT_S)

    async def _retry_refused_rejoins(self, now: float) -> None:
        """2026-09-06: re-send the join for rooms whose rejoin the server refused, once the tab is logged in;
        give up (room treated as gone: host abandon + panel bookkeeping) after ``rejoin_retries`` attempts."""
        refused = [t for t in list(_pvhb.REJOIN_REFUSED) if t in _pvhb.REJOINING]
        for t in list(_pvhb.REJOIN_REFUSED):
            if t not in _pvhb.REJOINING:            # the live |request| landed (or the room was reclaimed) meanwhile
                _pvhb.REJOIN_REFUSED.pop(t, None)
                self._rejoin_tries.pop(t, None)
        if not refused or now - self._last_rejoin_retry_at < self.rejoin_retry_s:
            return
        self._last_rejoin_retry_at = now
        try:
            named = bool(await self._eval(_LINK_NAMED_JS, self._uid))
        except Exception as exc:
            self.log(f"[online] rejoin retry: login check failed ({type(exc).__name__}) — waiting")
            return
        if not named:
            self.log(f"[online] rejoin retry for {len(refused)} room(s) waits — the tab is not logged in yet")
            return
        for t in refused:
            n = self._rejoin_tries.get(t, 0) + 1
            self._rejoin_tries[t] = n
            if n > self.rejoin_retries:
                why = _pvhb.REJOIN_REFUSED.pop(t, "?")
                self._rejoin_tries.pop(t, None)
                _pvhb.REJOINING.discard(t)
                self.log(f"[online] rejoin {t} still refused after {n - 1} retries ({why}) — giving up, room treated as gone")
                try:
                    abandon = getattr(self.host, "abandon_battle", None)
                    if callable(abandon) and t not in getattr(self.host, "_ended", set()):
                        abandon(t)
                except Exception as exc:
                    self.log(f"[online] abandon_battle({t}) failed (non-fatal): {exc!r}")
                self.room_gone(t)
                continue
            try:
                await self._eval(_LINK_REJOIN_JS, t)
                self.rejoin_retries_sent += 1
                self.log(f"[online] rejoin retry #{n}/{self.rejoin_retries} sent for {t}")
            except Exception as exc:
                self.log(f"[online] rejoin retry #{n} for {t} failed (non-fatal): {exc!r}")

    async def _resync_parked(self) -> None:
        """2026-10-01: a battle the host has had to PARK frames for (no battle object, no |init| — the reconnect's
        replayed log never reached it) gets a leave + re-join, which makes the server re-send the full log and the
        live |request|. Without it the battle sat dead until the timer ended it."""
        stale = getattr(self.host, "parked_older_than", None)
        if not callable(stale):
            return
        for tag, age in stale(self.resync_after_s):
            n = self._resync_tries.get(tag, 0) + 1
            self._resync_tries[tag] = n
            if n > self.resync_retries:
                if n == self.resync_retries + 1:
                    self.log(f"[online] {tag}: still no battle state after {self.resync_retries} resyncs — giving up "
                             f"(its frames keep parking; the other games are unaffected)")
                continue
            self.log(f"[online] {tag}: no battle state after the rejoin (frames parked {age:.0f}s) — leave + "
                     f"re-join the room so the server re-sends the full log (#{n})")
            try:
                await self._eval(_LINK_RESYNC_JS, tag)
            except Exception as exc:
                self.log(f"[online] resync {tag} failed (non-fatal): {exc!r}")
            touch = getattr(self.host, "touch_parked", None)
            if callable(touch):
                touch(tag)

    # ── the tick (its own task via ``start``; the consumer's idle branch calls it too) ──
    def _tab_closed(self) -> bool:
        try:
            return bool(self.page.is_closed())
        except Exception:                       # a fake page without is_closed / a page call on a dead driver
            return False

    @staticmethod
    def _is_target_closed(exc) -> bool:
        """Playwright's error for a page, context or browser that no longer exists (``TargetClosedError``; matched by
        name and message so this module never imports Playwright)."""
        return (type(exc).__name__ == "TargetClosedError"
                or "has been closed" in str(exc) or "Browser closed" in str(exc))

    def declare_gone(self, reason: str) -> None:
        """The browser / tab is gone (the USER closed the window, or Chromium died): stop for good — no reconnect, no
        probe — and tell the bot once (``on_gone``)."""
        if self.gone:
            return
        self.gone = True
        self.log(f"[online] the bot's BROWSER IS GONE ({reason}) — not reconnecting; stopping the bot")
        if self.on_gone is not None:
            try:
                self.on_gone()
            except Exception as exc:
                self.log(f"[online] stopping after the browser closed failed: {exc!r}")

    async def tick(self) -> None:
        if self._busy or self.gone:
            return
        if self._tab_closed():
            self.declare_gone("the tab is closed")
            return
        now = self._now()
        if self.closed_at is not None:
            await self._reconnect("page crashed" if self.crashed else "socket closed")
            return
        if _pvhb.REJOIN_REFUSED:
            await self._retry_refused_rejoins(now)
        await self._resync_parked()
        idle = now - self.last_rx
        if idle < self.probe_s:
            return
        if self.probe_sent_at is not None and self.probe_sent_at > self.last_rx:
            if idle >= self.dead_s:             # probed and STILL silent → half-open socket
                await self._reconnect(f"no frames for {idle:.0f}s, probe unanswered")
            return
        # first silence past probe_s: ask the socket itself, then ping the server
        try:
            state = await self._eval(_LINK_STATE_JS)
        except Exception as exc:
            self.log(f"[online] link probe: page.evaluate failed ({type(exc).__name__}) — waiting")
            self.probe_sent_at = now
            return
        if state != 1:
            await self._reconnect(f"socket readyState={state}")
            return
        try:
            await self._eval(_LINK_PROBE_JS, self.username)
        except Exception as exc:
            self.log(f"[online] link probe send failed ({type(exc).__name__}) — waiting")
        self.probe_sent_at = now
        self.probes += 1

    async def run(self, interval_s: float = 2.0, stop=None, sleep=asyncio.sleep) -> None:
        """2026-09-06: the standalone watchdog loop. Before this the tick ran ONLY from the consumer's idle branch,
        so a consumer parked inside a hung page call (the "Aw, Snap!" case) also silenced the watchdog. A tick's
        exception is logged, never fatal. Ends once the browser is gone."""
        while (stop is None or not stop.is_set()) and not self.gone:
            await sleep(interval_s)
            try:
                await self.tick()
            except Exception as exc:              # noqa: BLE001
                self.log(f"[online] link watchdog task error (non-fatal): {exc!r}")

    def start(self, loop, interval_s: float = 2.0):
        if self._task is None or self._task.done():
            self._task = loop.create_task(self.run(interval_s))
        return self._task

    def stop(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def _live_tags(self) -> list:
        ended = getattr(self.host, "_ended", set())
        return [t for t, b in list(getattr(self.host, "battles", {}).items())
                if t not in ended and not getattr(b, "finished", False)]

    async def _ensure_named(self) -> bool:
        try:
            await self.page.wait_for_function(_LINK_NAMED_JS, arg=self._uid, timeout=8000)
            return True
        except Exception:
            pass
        try:                                    # scripted re-login: same steps as _login, no 5-min wait
            await self.page.evaluate("(n) => app.user.rename(n)", self.username)
            await self.page.fill("input[name=password]", self.password, timeout=8000)
            await self.page.click("button[type=submit]", timeout=4000)
            await self.page.wait_for_function(_LINK_NAMED_JS, arg=self._uid, timeout=15000)
            return True
        except Exception as exc:
            self.log(f"[online] re-login FAILED ({type(exc).__name__}) — log in MANUALLY in the bot window")
            return False

    async def _resend_avatar(self) -> None:
        """2026-10-06: put our avatar back on the new connection (non-fatal; nothing when none is configured)."""
        try:
            av = self.avatar() if callable(self.avatar) else self.avatar
            av = (av or "").strip()
            if not av:
                return
            await self._eval("(a) => app.socket.send('|/avatar ' + a)", av)
            self.log(f"[online] avatar re-sent after the reconnect: {av}")
        except Exception as exc:
            self.log(f"[online] avatar re-send failed (non-fatal): {exc!r}")

    async def _reconnect(self, reason: str) -> None:
        if self.gone:
            return
        now = self._now()
        if not self.reconnect_enabled:
            if now - self._last_off_warn >= 30.0:
                self.log(f"[online] LINK DOWN ({reason}) — auto-reconnect is OFF (VD_LINK_RECONNECT=0)")
                self._last_off_warn = now
            return
        if now - self.last_reconnect_at < self.cooldown_s:
            return                              # a reconnect just ran — let it settle, retry after cooldown
        self._busy = True
        self.reconnects += 1
        t0 = now
        live = self._live_tags()
        self.log(f"[online] LINK DOWN ({reason}) — reconnecting (#{self.reconnects}); "
                 f"live battles: {', '.join(live) if live else 'none'}")
        for t in live:                          # forget BEFORE the replay lands (see class doc)
            try:
                self.host.forget_battle(t)
            except Exception as exc:
                self.log(f"[online] forget_battle({t}) failed (non-fatal): {exc!r}")
            _pvhb.REJOINING.add(t)
        ok, named = False, False
        if not self.crashed:                            # 2026-09-06: why did it close? (a crashed tab cannot answer)
            await self._read_close_detail()
        try:
            await self._navigate_back()
            await self.page.wait_for_function(_LINK_OPEN_JS, timeout=25000)
            self.last_rx = self._now()
            self.closed_at = None
            self.probe_sent_at = None
            self.crashed = False
            named = await self._ensure_named()
            if named:
                await self._resend_avatar()
            if self.prefs:
                try:
                    await self.page.evaluate(_CLIENT_PREFS_JS, self.prefs)
                except Exception:
                    pass
            try:
                await _default_format(self.page, "online")
            except Exception:
                pass
            for t in live:                      # the client re-joins live games itself; this is the belt
                try:
                    await self._eval(_LINK_REJOIN_JS, t)
                except Exception as exc:
                    self.log(f"[online] rejoin {t} failed (non-fatal): {exc!r}")
            ok = True
            self.log(f"[online] LINK RECONNECTED in {self._now() - t0:.1f}s"
                     f"{'' if named else ' (NOT logged in!)'}; rejoining {len(live)} battle(s)")
        except Exception as exc:
            if self._is_target_closed(exc) or self._tab_closed():
                self.declare_gone(f"{type(exc).__name__} while reconnecting")   # nothing left to reload
            else:
                self.log(f"[online] reconnect FAILED ({exc!r}) — retrying after {self.cooldown_s:.0f}s")
                self.closed_at = self._now()    # stay 'down' → the next tick retries after the cooldown
        finally:
            self._busy = False
            self.last_reconnect_at = self._now()
        if ok:
            c = (self.ctrl_ref or {}).get("c")
            if c is not None and hasattr(c, "on_reconnected"):
                try:
                    c.on_reconnected(live)
                except Exception as exc:
                    self.log(f"[online] panel on_reconnected failed (non-fatal): {exc!r}")

    async def _navigate_back(self) -> None:
        """Bring the tab back: a plain reload for a dead socket; a NAVIGATION to the client URL after a renderer
        crash (a crashed tab has no document to reload — what the USER's manual refresh did on 2026-09-06), and
        the same navigation as the fallback when the reload itself fails. Without a ``client_url`` (old callers,
        tests) the reload's error propagates as before."""
        if self.crashed and self.client_url:
            await self.page.goto(self.client_url, wait_until="domcontentloaded", timeout=25000)
            return
        try:
            await self.page.reload(wait_until="domcontentloaded", timeout=25000)
        except Exception as exc:
            if not self.client_url:
                raise
            self.log(f"[online] reload failed ({type(exc).__name__}) — navigating to the client instead")
            await self.page.goto(self.client_url, wait_until="domcontentloaded", timeout=25000)

    def room_gone(self, tag: str) -> None:
        """Consumer hook: a rejoined room no longer exists → tell the panel (run bookkeeping)."""
        c = (self.ctrl_ref or {}).get("c")
        if c is not None and hasattr(c, "room_gone"):
            c.room_gone(tag)

    def banner(self) -> str:
        return (f"[online] link watchdog ACTIVE — probe after {self.probe_s:.0f}s idle, reconnect on "
                f"socket close, page crash ('Aw, Snap!') or after {self.dead_s:.0f}s silence; own task"
                f"{' + ' if self._task is not None else ' (not started) + '}the consumer's idle tick; page calls time out "
                f"at {_pvhb.PAGE_CALL_TIMEOUT_S:.0f}s; auto-reconnect "
                f"{'ON' if self.reconnect_enabled else 'OFF (detect + log only, VD_LINK_RECONNECT=0)'}")

    def status(self) -> dict:
        return {"enabled": self.reconnect_enabled, "down": self.closed_at is not None,
                "idle_s": round(max(0.0, self._now() - self.last_rx), 1),
                "reconnects": self.reconnects, "probes": self.probes, "frames": self.frames,
                "page_crashes": self.page_crashes, "rejoin_retries": self.rejoin_retries_sent,
                "rejoin_refused": sorted(_pvhb.REJOIN_REFUSED), "last_close": self.last_close,
                "foreign_sockets": self.foreign_sockets}


def _write_session_summary(session_log: Path, note: str, tally: dict) -> None:
    """On session exit (2026-07-10, USER): append the era benchmark report + refresh the
    observed-meta aggregate — the grind loop's bookkeeping, automated. Never raises."""
    try:
        _slog(session_log, f"=== session end — tally AI {tally.get('ai', 0)} / "
                           f"opp {tally.get('you', 0)} / draws {tally.get('draw', 0)}")
        from v_dance.eval.human_benchmark_report import load_rows, report_text
        if BENCH_LOG.is_file():
            rows = [r for r in load_rows(BENCH_LOG) if r.get("note") == note]
            if rows:
                _slog(session_log, report_text(rows))
        import re as _re
        from v_dance.datatools.observed_meta import DOSSIER_DIR, _display_names, aggregate
        m = _re.search(r"(reg[a-z0-9]+)", BATTLE_FORMAT or "")
        reg = m.group(1) if m else "regma"
        data = aggregate(DOSSIER_DIR, fmt=BATTLE_FORMAT, names=_display_names(reg))
        out = _REPO / "data" / f"observed_meta_{reg}.json"
        out.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        _slog(session_log, f"observed-meta refreshed: {data['n_opponents']} opponents / "
                           f"{data['n_games']} games / {len(data['pokemon'])} species -> {out}")
    except Exception as exc:                       # bookkeeping must never break shutdown
        _slog(session_log, f"(session summary failed: {exc!r})")


def player_ratings_from_battle(b, username: str):
    """2026-09-05 (B2's opponent-rating weights were inert — 'known 0/289'): the PRE-battle ratings of both players,
    read from poke-env's ``|player|`` parse (``battle._players``: username / player / avatar / rating, the rating a
    string). On the browser transport the post-battle ``|raw|`` rating lines never reach poke-env (the ended-tag guard
    drops them), so ``battle.rating`` / ``opponent_rating`` stay None — they remain the fallback. Returns
    ``(ours, theirs)``; None when unknown (an unrated game has no rating in its player lines)."""
    ours = theirs = None
    me = _pvhb._toid(username or "")
    for p in (getattr(b, "_players", None) or []):
        if not isinstance(p, dict):
            continue
        try:
            r = int(str(p.get("rating") or "").strip()[:4])
        except (TypeError, ValueError):
            continue
        if me and _pvhb._toid(str(p.get("username") or "")) == me:
            ours = r
        else:
            theirs = r
    if ours is None:
        ours = getattr(b, "rating", None)
    if theirs is None:
        theirs = getattr(b, "opponent_rating", None)
    return ours, theirs


def _wrap_bench_recording(host: BattleHost, session_id: str, note: str,
                          ckpt: Path, tp_ckpt: Path, arm_of=None, recorder=None) -> None:
    """Append a bench-JSONL row for every finished battle. Hook = host.end_battle (the consumer
    calls it exactly once per battle, while the battle object is still in host.player._battles),
    so recording needs zero changes to the reused consumer."""
    orig = host.end_battle
    state = {"n": 0}

    def end_battle(tag: str) -> None:
        try:
            b = host.player._battles.get((tag or "").lstrip(">"))
            if b is not None and getattr(b, "finished", False):
                state["n"] += 1
                won = getattr(b, "won", None)
                # 2026-09-05 (B2 was inert — 'known 0/289'): both PRE-battle ratings from the |player| lines
                rating_before, opp_rating_before = player_ratings_from_battle(
                    b, getattr(host.player, "username", None) or "")
                if recorder is not None:           # W3b-0: seal this game's RL trajectory (±1 terminal)
                    try:
                        lost = getattr(b, "lost", None)
                        recorder.finish(tag, b, won=(None if won is None else bool(won)),
                                        lost=(None if lost is None else bool(lost)),
                                        opponent=getattr(b, "opponent_username", None),
                                        rating_before=rating_before,
                                        opp_rating_before=opp_rating_before,
                                        turn=getattr(b, "turn", None))
                    except Exception as exc:
                        print(f"[online] ladder record finish failed (non-fatal): {exc!r}")
                # 2026-09-02 (lanes): the arm BOUND to this tag, not whatever the player's default
                # stack happens to be while several games run at once.
                arm_name, arm_pinned = (arm_of(tag) if arm_of is not None else (None, False))
                if arm_name is None:
                    arm_name = getattr(host.player, "_arm_name", None)
                    arm_pinned = bool(getattr(host.player, "_arm_pinned", False))
                row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "session_id": session_id, "note": note, "game_idx": state["n"],
                       "battle_tag": getattr(b, "battle_tag", tag),
                       "ai_team": getattr(host.player, "_team_name", None),
                       "human_team": None,
                       "opponent": getattr(b, "opponent_username", None),
                       "result": "ai" if won else ("draw" if won is None else "human"),
                       "turns": getattr(b, "turn", None),
                       "rating": rating_before,                 # 2026-09-05: from the |player| lines (was None)
                       "opponent_rating": opp_rating_before,
                       "ckpt": str(ckpt), "tp_ckpt": str(tp_ckpt),
                       # 2026-09-01 (era-5 W0): which bandit arm played this game (None = no bandit)
                       "arm": arm_name}
                if arm_pinned:
                    row["pinned"] = True           # 2026-09-02 serve-mode pin: a frozen-block game
                if _ACCOUNT_ID:
                    row["account"] = _ACCOUNT_ID   # 2026-10-02: which ladder account played it
                # 2026-10-02 (USER: "the two accounts may fight each other"): Showdown never matches two same-IP
                # users on the ladder (ladders.ts), so this should never fire — a tripwire, not a counter. A game
                # against our OWN other account is flagged so every read can drop it (it is not a human game).
                if _ACC.userid(row["opponent"]) in _OWN_ACCOUNTS - {_ACCOUNT_ID}:
                    row["self_match"] = True
                    _warn = (f"[online] ⚠ SELF-MATCH: {row['battle_tag']} was against our own account "
                             f"{row['opponent']} — flagged self_match in the bench row (exclude it from every read)")
                    print(_warn)
                    _slog(LOG_DIR / f"online_{session_id}.log", "    " + _warn)
                append_jsonl(BENCH_LOG, row)       # locked: a second account's bot appends too
                # session detail log (2026-07-10): one human-readable line per game as it lands
                _slog(LOG_DIR / f"online_{session_id}.log",
                      f"{row['ts']}  game {row['game_idx']:>3}  {row['result'].upper():<5} "
                      f"vs {(row['opponent'] or '?'):<20} {row['turns']}t  "
                      f"team {row['ai_team'] or '?'}  {row['battle_tag']}"
                      + (f"  arm {row['arm']}" if row.get("arm") else ""))
                # B-L2 dossier capture (passive; never raises) — key data for online opponents.
                from v_dance.play.opponent_dossier import summary, update_from_battle
                if update_from_battle(b, row["result"],
                                      our_team=row["ai_team"], note=note):
                    s = summary(row["opponent"] or "")
                    print(f"[online] dossier: {s}")
                    _slog(LOG_DIR / f"online_{session_id}.log", f"    dossier: {s}")
                # 2026-09-02 (USER): the panel's game-done tap — matchup tables + thought feed.
                if getattr(_pvhb, "GAME_DONE_HOOK", None) is not None:
                    try:
                        _pvhb.GAME_DONE_HOOK(tag, b, row)
                    except Exception as exc:
                        print(f"[online] game-done hook failed (non-fatal): {exc!r}")
        except Exception as exc:                       # recording must never break play
            print(f"[online] bench-record failed (non-fatal): {exc!r}")
        orig(tag)

    host.end_battle = end_battle  # type: ignore[method-assign]


async def run(args, username: str, password: str, ckpt: Path, tp_ckpt: Path,
              account: Optional["_ACC.Account"] = None) -> dict:
    from playwright.async_api import async_playwright

    if account is None:                            # callers before 2026-10-02: the .env's account 1
        account = _ACC.Account(1, username, password, (_ENV.get("PS_AVATAR") or "").strip())
    teams = _load_pool()
    if not teams:
        raise SystemExit(f"[online] no teams in the {BATTLE_FORMAT} pool.")
    ai_pool = [n for n, _ in teams]
    if args.ai_team and args.ai_team not in ai_pool:
        raise SystemExit(f"[online] --ai-team {args.ai_team!r} not in the pool ({ai_pool[:10]} …)")

    session_id = f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{os.getpid()}"
    host = BattleHost(team=teams[0][1], username=username,       # username → correct battle side
                      model_path=ckpt, team_chooser_path=tp_ckpt,
                      adapt_rules=args.adapt_rules,
                      use_dossier=args.dossier,              # S1 L2b (default OFF)
                      # HTML replays (S4 online protocol: the stop-loss review + Phase-3 data)
                      live_dir=BENCH_DIR / "live", save_replays=True,
                      replay_dir=BENCH_DIR / "replays" / session_id, replay_label="online",
                      # Type_C training copy (2026-07-10, USER): real games → corpus folder
                      replay_copy_dir=_REPO / "data" / "vods" / "Type_C")
    def _arm_of(tag):                              # lanes (2026-09-02): the arm BOUND to this tag
        b = bandit                                 # assigned below, before any game can end
        if b is None:
            return None, False
        return b.arm_for(tag), b.pinned_for(tag)

    def _arm_info(tag):                            # W3b-0: what the recorder stamps per game
        b = bandit
        player = host.player
        if b is None:
            return {"arm": None, "pinned": False,
                    "tau": float(getattr(player, "_temperature", 0.0) or 0.0),
                    "top_p": float(getattr(player, "_top_p", 1.0) or 1.0),
                    "pair_decode": bool(getattr(getattr(player, "_model", None), "_pair_decode", False))}
        name = b.arm_for(tag)
        arm = b.by_name.get(name) if name else None
        model = None
        try:                                       # the arm's own model (lanes: not the default stack)
            model = (_bundles.get(name) or {}).get("model") if name else None
        except Exception:
            model = None
        if model is None:
            model = getattr(player, "_model", None)
        return {"arm": name, "pinned": b.pinned_for(tag),
                "tau": float(arm.tau) if arm else 0.0, "top_p": float(arm.top_p) if arm else 1.0,
                "pair_decode": bool(getattr(model, "_pair_decode", False)),
                "adapt_rules": (arm.adapt_rules_for(bool(args.adapt_rules)) if arm
                                else bool(args.adapt_rules))}

    # W3b-0 (2026-09-02): every ladder game as an RL trajectory (docs/w3b_ladder_ppo_design.md §4).
    recorder = None
    if os.environ.get("VD_LADDER_RECORD", "1").strip() != "0" and not args.dry_run:
        try:
            from v_dance.ladder.recorder import LADDER_RL_DIR, LadderRecorder
            recorder = LadderRecorder(host.player, LADDER_RL_DIR / BATTLE_FORMAT / f"{session_id}.jsonl",
                                      session_id=session_id, fmt=BATTLE_FORMAT, arm_info=_arm_info,
                                      adapt_rules=bool(args.adapt_rules))
            print(recorder.banner())
            _slog(LOG_DIR / f"online_{session_id}.log", "    " + recorder.banner())
        except Exception as exc:
            print(f"[online] ladder recorder failed to start (non-fatal): {exc!r}")
            recorder = None
    else:
        print("[online] ladder recorder OFF")

    _wrap_bench_recording(host, session_id, args.bench_note, ckpt, tp_ckpt, arm_of=_arm_of,
                          recorder=recorder)
    print(f"[online] replays -> {BENCH_DIR / 'replays' / session_id}")

    # Ladder-rating capture (2026-07-10): the post-battle |raw| rating lines arrive after the
    # game row is written, so they land as separate crash-safe "rating_update" rows keyed by
    # battle_tag; human_benchmark_report joins them onto the game rows at read time.
    # 2026-09-01 (rating reflector): the line reads "OLD &rarr; NEW". ``rating`` /
    # ``opponent_rating`` keep the PRE-battle number (poke-env's semantics, what play_ladder rows
    # hold, what the report joins on); ``*_after`` is the POST-battle number the profile page
    # shows — the panel's current rating, the per-regulation peaks and the bandit reward use it.
    def _rating_change_row(tag: str, user: str, old: int, new: int) -> None:
        us = _pvhb._toid(user) == _pvhb._toid(username)
        key = "rating" if us else "opponent_rating"
        arm = ((bandit.arm_for(tag) if bandit is not None else getattr(host.player, "_arm_name", None))
               if us else None)                    # lanes (2026-09-02): the arm BOUND to this tag
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "type": "rating_update", "session_id": session_id,
               "battle_tag": tag, key: old, key + "_after": new}
        pinned = bool(arm) and (bandit.pinned_for(tag) if bandit is not None
                                else bool(getattr(host.player, "_arm_pinned", False)))
        if arm:
            row["arm"] = arm
        if pinned:
            row["pinned"] = True                   # 2026-09-02 serve-mode pin: a frozen-block game
        if _ACCOUNT_ID:
            row["account"] = _ACCOUNT_ID           # 2026-10-02: which ladder account (two accounts)
        append_jsonl(BENCH_LOG, row)
        _slog(LOG_DIR / f"online_{session_id}.log",
              f"    rating: {user} {old} ({'us' if us else 'them'}) → {new}  {tag}"
              + (f"  arm {arm}{' (pinned)' if pinned else ''}" if arm else ""))

    _pvhb.RATING_HOOK = None                        # the panel chains its confirm logic here
    _pvhb.RATING_CHANGE_HOOK = _rating_change_row
    session_log = LOG_DIR / f"online_{session_id}.log"
    _slog(session_log, f"=== ONLINE session {session_id} — {username} @ {args.client_url}"
                       + (f"  (account {account.slot})" if account.slot != 1 else ""))
    _slog(session_log, f"    format {BATTLE_FORMAT}  note {args.bench_note!r}")
    _slog(session_log, f"    ckpt {ckpt}\n    tp   {tp_ckpt}")
    print(f"[online] session log -> {session_log}")
    # The reused consumer/_credit print + fall back on the module's _AI_NAME; online, the AI IS
    # the .env account. (The local harness isn't running in this process — safe to repoint.)
    _pvhb._AI_NAME = username

    # Team-pick wrapper: remember the picked name (for the bench row), and make .env
    # VD_DEFAULT_TEAM the RANDOM-fallback — an explicitly OPENED Teambuilder team still wins.
    # 2026-07-10 control panel: a team pinned in the panel OUTRANKS everything (the panel's
    # dropdown is the user's live 'use this team' gesture; challenge-accepts honour it too).
    # 2026-10-02: os.environ first — account N's VD_DEFAULT_TEAM_N lands there (accounts.knob_overrides)
    default_team = os.environ.get("VD_DEFAULT_TEAM") or _ENV.get("VD_DEFAULT_TEAM")
    _orig_pick = _pvhb._pick_ai_team
    ctrl_ref: dict = {"c": None}                   # filled after login (the panel needs the page)

    # 2026-09-01 (era-5 W0): the serve-side bandit — the ladder picks between candidate
    # checkpoints / serve knobs per game. OFF when VD_BANDIT=0 or no config file exists
    # (then the deployed stack plays every game, byte-identical to before).
    bandit = None
    if os.environ.get("VD_BANDIT", "1").strip() != "0":
        try:
            from v_dance.play import serve_bandit as _SB
            # 2026-10-02 (two accounts): account N may have its own config (VD_BANDIT_CONFIG_N, else
            # config/serve_bandit_N.json when it exists) and ALWAYS has its own state file.
            _cfg = _ACC.bandit_config_path(account.slot, lambda k: os.environ.get(k) or _ENV.get(k),
                                           _SB.DEFAULT_CONFIG)
            if _cfg.is_file():
                _arms = _SB.load_arms(_cfg)
                if _arms:
                    _arm_cache: dict = {}
                    _bundles: dict = {}

                    def _bundle_for(arm):
                        if arm.name not in _bundles:
                            _bundles[arm.name] = _SB.load_bundle(
                                arm, _arm_cache, default_battle=ckpt, default_tp=tp_ckpt,
                                adapt_rules_default=bool(args.adapt_rules))   # τ arms: forced OFF
                        return _bundles[arm.name]

                    bandit = _SB.ServeBandit(
                        _arms, fmt=BATTLE_FORMAT,
                        state_path=_ACC.bandit_state_path(account, BATTLE_FORMAT, _SB.STATE_DIR),
                        applier=lambda arm: _SB.apply_bundle(host.player, _bundle_for(arm)),
                        **_SB.config_params(_cfg))
                    # 2026-09-02 (lanes): each battle decides under the arm BOUND to its tag, so
                    # several games under different arms can run at once (serve_bandit.arm_scope).
                    _b = bandit

                    def _resolve_bundle(tag):
                        name = _b.arm_for(tag)
                        return _bundle_for(_b.by_name[name]) if name in _b.by_name else None

                    host.player._arm_resolver = _resolve_bundle
                    _pin_note = _SB.apply_env_pin(bandit, os.environ.get("VD_BANDIT_PIN"))
                    print(bandit.banner())
                    _slog(session_log, "    " + bandit.banner())
                    _cfg_note = (f"[online] bandit config {_cfg.name} · state {bandit.state_path.name} "
                                 f"({account.label})")
                    print(_cfg_note)                   # launch echo: which arms this ACCOUNT serves
                    _slog(session_log, "    " + _cfg_note)
                    if _pin_note:                  # launch echo for the frozen mode
                        print(_pin_note)
                        _slog(session_log, "    " + _pin_note)
            else:
                print(f"[online] serve bandit OFF (no config at {_cfg})")
        except Exception as exc:
            print(f"[online] serve bandit failed to start (non-fatal — incumbent only): {exc!r}")
            bandit = None

    async def _pick(page, pool, pin):
        # ⚠ MUST match _pvhb._pick_ai_team's signature: _ai_consumer's challenge-accept path calls it,
        # and a mismatch raises TypeError on every accept (caught + swallowed as "accept failed"), so
        # the online bot would silently decline all direct challenges.
        c = ctrl_ref.get("c")
        if c is not None and getattr(c, "bandit", None) is not None:
            c.apply_next_arm("challenge")          # idempotent: the panel's search path already did
        if c is not None and c.team_pin and c.team_pin in pool:
            host.player._team_name = c.team_pin
            return c.team_pin, "control panel"
        nm, src = await _orig_pick(page, pool, pin)
        if src == "random" and default_team in pool:
            nm, src = default_team, ".env default"
        host.player._team_name = nm
        return nm, src

    _pvhb._pick_ai_team = _pick

    tally = {"ai": 0, "you": 0, "draw": 0}
    stop = asyncio.Event()
    async with async_playwright() as pw:
        # 2026-09-29: 4 socket closes in ~15 min on the new Chromium build (playwright 1.63, chromium-1243) vs 1 in
        # 8 h the night before — keep a backgrounded / occluded / minimised window's timers and renderer at full
        # speed so the client's SockJS heartbeats and the page calls are never throttled.
        browser = await pw.chromium.launch(headless=False, args=[
            "--window-size=1280,900", "--disable-background-timer-throttling",
            "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding"])
        stop_when_browser_closes(browser, stop, print)   # 2026-10-05: closing the window ENDS the bot (09-29 zombie)
        link = None
        _blocked = None                                  # 2026-10-06: the ad / tracker blocking counts
        try:
            frame_q: asyncio.Queue = asyncio.Queue()
            ctx = await browser.new_context(no_viewport=True)
            if os.environ.get("VD_BLOCK_ADS", "1").strip() != "0":   # 2026-10-06: see block_third_party
                _blocked = await block_third_party(ctx, args.client_url)
            await ctx.add_init_script(_WS_CLOSE_TRACE_JS)   # every load, before the client's scripts (close reasons)
            page = await ctx.new_page()
            # 2026-09-01 link watchdog (USER: mid-battle disconnects) — see LinkWatch.
            _prefs = None
            if _ENV.get("PS_CLIENT_PREFS"):
                try:
                    _prefs = json.loads(_ENV["PS_CLIENT_PREFS"])
                except Exception:
                    _prefs = None
            link = LinkWatch(page=page, host=host, username=username, password=password,
                             loop=asyncio.get_running_loop(),
                             log=lambda t: (print(t), _slog(session_log, "    " + t)),
                             probe_s=float(os.environ.get("VD_LINK_PROBE_S") or 15.0),
                             dead_s=float(os.environ.get("VD_LINK_DEAD_S") or 25.0),
                             reconnect=(os.environ.get("VD_LINK_RECONNECT", "1").strip() != "0"),
                             prefs=_prefs, ctrl_ref=ctrl_ref, client_url=args.client_url,
                             on_gone=stop.set,
                             avatar=lambda: (_ENV.get(_AVATAR_KEY) or account.avatar or ""))

            def _on_frame(p) -> None:              # incoming: SockJS unwrap → consumer feed
                link.on_raw_frame(p)               # RAW clock first: SockJS heartbeats count here
                for msg in _sockjs_unwrap(p):
                    frame_q.put_nowait(msg)
                    c = ctrl_ref.get("c")          # control panel's read-only frame tap
                    if c is not None:
                        c.tap_frame(msg)

            def _on_ws(ws) -> None:
                _wire_socket(ws, link, _on_frame, _sync_avatar_from_send)

            page.on("websocket", _on_ws)
            page.on("crash", link.on_page_crash)   # 2026-09-06: the "Aw, Snap!" tab → navigate back (LinkWatch)
            # 2026-10-06: the first load / socket / login RETRY a transient network fault (see _open_client)
            if not await _connect_and_login(page, args.client_url, username, password, stop=stop):
                raise SystemExit("[online] login did not complete — aborting.")
            if account.avatar:                     # PS_AVATAR (account 1) / PS_AVATAR_<N>
                await page.evaluate("(a) => app.socket.send('|/avatar ' + a)", account.avatar)
            if _ENV.get("PS_CLIENT_PREFS"):        # 2026-07-10: USER's default client settings
                try:
                    _n = await page.evaluate(_CLIENT_PREFS_JS, json.loads(_ENV["PS_CLIENT_PREFS"]))
                    print(f"[online] applied {_n} client prefs from .env PS_CLIENT_PREFS")
                except Exception as exc:
                    print(f"[online] PS_CLIENT_PREFS failed (non-fatal): {exc!r}")
            if not args.no_import:
                failed = await page.evaluate(_IMPORT_TEAMS_JS, [BATTLE_FORMAT, teams])
                if failed:
                    print(f"[online] WARNING: {len(failed)} team import(s) failed: {failed[:8]}")
                print(f"[online] {len(teams) - len(failed)} pool teams available in the Teambuilder")
            await _default_format(page, "online")
            # arm the watchdog only once the tab is logged in + set up (its tick runs from the
            # consumer's idle branch; verify-flag-uptake rule: the banner is the launch echo).
            _pvhb.LINK_TICK = link.tick
            _pvhb.ROOM_GONE_HOOK = link.room_gone
            link.start(asyncio.get_running_loop())   # 2026-09-06: the watchdog's OWN task (a parked consumer no longer silences it)
            print(link.banner())
            _slog(session_log, "    " + link.banner())
            # 2026-09-29 (USER: "the site elo is the absolute truth"): poll the ladder's own numbers
            _site_period = float(os.environ.get("VD_SITE_SYNC_S") or 120.0)
            if _site_period > 0:
                _site_task = asyncio.create_task(_site_sync_loop(
                    username, BATTLE_FORMAT, ctrl_ref,
                    lambda t: (print(t), _slog(session_log, "    " + t)), _site_period))
                print(f"[online] site rating sync ON — every {_site_period:.0f}s (VD_SITE_SYNC_S=0 turns it off)")
            # 2026-09-02 (USER): battle-timer mode — immediate vs the per-room grace (launch echo)
            _pvhb.TIMER_IMMEDIATE = _timer_immediate_env()
            _tb = _timer_banner(_pvhb.TIMER_IMMEDIATE, _pvhb._OPP_TIMER_S)
            print(_tb)
            _slog(session_log, "    " + _tb)
            # 2026-09-03 (USER): open team sheets — accept the offer / reject (launch echo)
            _pvhb.OTS_ACCEPT = _ots_accept_env()
            _ob = _ots_banner(_pvhb.OTS_ACCEPT)
            print(_ob)
            _slog(session_log, "    " + _ob)

            # 2026-07-10 (USER): local control server — ladder-run count / team pin / private
            # challenges / auto-accept, all without touching the bot window. Its HTTP API must keep
            # running (Mission Control's 'Online bot' tab is now the UI — it PROXIES this server;
            # it can't drive the Playwright page itself). 2026-07-13 (USER): the standalone panel
            # WINDOW no longer auto-opens (redundant with Mission Control) — pass --panel-window to
            # restore the popup. NOT in --dry-run: the consumer isn't serving there.
            if args.control_port and not args.dry_run:
                try:
                    from v_dance.online.panel import start_control_ui
                    ctrl_ref["c"] = start_control_ui(
                        page=page, host=host, tally=tally, ai_pool=ai_pool,
                        fmt=BATTLE_FORMAT, username=username,
                        loop=asyncio.get_running_loop(), env_path=_REPO / ".env",
                        port=args.control_port, open_browser=args.panel_window,
                        # 2026-10-02 (two accounts): refuse only a bot already on THIS account, in
                        # either account's port range; share the per-IP search budget; seed the
                        # all-time peaks from this account's rows only.
                        guard_ports=_ACC.all_panel_ports(),
                        prep_ledger=_ACC.PrepLedger(account.userid),
                        account_slot=account.slot, account_id=account.userid,
                        primary_account_id=_ACC.primary_userid(_ENV),
                        team_pin_default=args.ai_team or default_team,
                        auto_close_default=(_ENV.get("VD_AUTO_CLOSE_ROOMS", "0").strip() == "1"),
                        log_line=lambda t: _slog(session_log, t),
                        bench_path=BENCH_LOG,          # all-time peak elo per regulation (2026-09-01)
                        bandit=bandit,                 # era-5 W0 serve-side bandit (None = off)
                        lanes_default=_int_env("VD_LADDER_LANES", 1),   # 2026-09-02 games at once
                        # 2026-09-02 (USER): matchup tables (session + all-time per team, seeded
                        # from the dossiers; VD_MATCHUPS=0 = off) + the "what the nets are
                        # thinking" feed (VD_THOUGHT_FEED=0 = off)
                        session_id=session_id, belief=_panel_belief(),
                        dossier_dir=_DOSSIER_DIR,
                        matchups=os.environ.get("VD_MATCHUPS", "1").strip() != "0",
                        thoughts=os.environ.get("VD_THOUGHT_FEED", "1").strip() != "0")
                    _ctrl = ctrl_ref["c"]
                    _ctrl.recorder = recorder      # W3b-0: status shows games/steps recorded
                    _ctrl.link = link                  # link status in the panel / Mission Control
                    print(f"[online] control server on {_ctrl.url}  —  drive it from Mission Control's "
                          f"'Online bot' tab (or open that URL for the standalone panel).")
                except Exception as exc:
                    from v_dance.online.panel import DuplicateBotError
                    if isinstance(exc, DuplicateBotError):
                        # 2026-09-03: a second bot on this account would play the SAME battles as
                        # the running one and lose every order — refuse to serve, loudly.
                        msg = f"[online] REFUSED TO START — {exc}"
                        print(msg)
                        _slog(session_log, "    " + msg)
                        raise SystemExit(3)
                    print(f"[online] control panel failed to start (non-fatal): {exc!r}")

            print("\n" + "=" * 64)
            print(f"  ONLINE — {username} @ {args.client_url}   format {BATTLE_FORMAT}   [account {account.slot}]")
            print(f"  battle ckpt : {ckpt}")
            print(f"  TP ckpt     : {tp_ckpt}")
            print(f"  bench       : session {session_id} (note {args.bench_note!r}) -> {BENCH_LOG}")
            if ctrl_ref["c"] is not None:
                print(f"  control     : {ctrl_ref['c'].url}  (ladder runs / challenges / auto-accept)")
            print("  YOU find the matches in this window (ladder Battle! / send a challenge).")
            print(f"  Incoming challenges in {BATTLE_FORMAT} are AUTO-ACCEPTED (toggle in the panel).")
            print(f"  AI team per battle = control-panel pin, else --ai-team, else the team OPEN "
                  f"in the Teambuilder, else random. Ctrl-C here to stop.")
            print("=" * 64 + "\n")
            sys.stdout.flush()
            if args.dry_run:
                print("[online] DRY RUN — no battles will be played; Ctrl-C (or close the window) to exit.")
                while not page.is_closed() and not stop.is_set():   # window closed = auto-Ctrl-C, as the consumer
                    await asyncio.sleep(1.0)
                print("[online] browser window closed — exiting dry run.")
                return tally
            await _ai_consumer(page, host, frame_q, ai_pool, tally, stop, args.ai_team)
        finally:
            if link is not None:                   # 2026-10-05: its own task must not outlive the session
                link.stop()
            _pvhb.LINK_TICK = None                 # disarm the watchdog hooks (process-global)
            _pvhb.ROOM_GONE_HOOK = None
            _pvhb.REJOINING.clear()
            _pvhb.RATING_CHANGE_HOOK = None
            if bandit is not None:
                bandit.save()
            if ctrl_ref.get("c") is not None:      # stop the panel's HTTP thread (best-effort)
                ctrl_ref["c"].stop()
            stop.set()                             # 2026-10-06: OUR close is not "the USER closed the window"
            if _blocked:
                _top = sorted(_blocked["hosts"].items(), key=lambda kv: -kv[1])[:5]
                print(f"[online] ad / tracker blocking: {_blocked['n']} third-party request(s) blocked this "
                      f"session" + (" — top: " + ", ".join(f"{h} x{n}" for h, n in _top) if _top else ""))
            try:
                await browser.close()
            except Exception:
                # window-close auto-stop: the browser (and its driver pipe) are already gone —
                # close() then raises "Connection closed while reading from the driver". Benign.
                pass
            _write_session_summary(session_log, args.bench_note, tally)
            print(f"[online] session summary + era report -> {session_log}")
            # 2026-07-10 (USER): keep Type_C training-clean automatically — DELETE any junk
            # replays this session recorded (turn-1 forfeit/timeout/disconnect: nothing to learn,
            # and the elo they granted is already captured in the bench rows regardless).
            # 2026-10-06 (USER): ONLY this session's replays (<session_id>_*.html) — the whole folder
            # (~19k files) kept both bots alive ~10 min after the session; the full sweep is manual
            # (python -m v_dance.datatools.filter_type_c --apply).
            try:
                _tc = _REPO / "data" / "vods" / "Type_C"
                if _tc.is_dir():
                    from v_dance.datatools.filter_type_c import run as _filter_type_c
                    _filter_type_c(_tc, apply=True, pattern=f"{session_id}_*.html")
            except Exception as exc:
                print(f"[online] Type_C junk filter failed (non-fatal): {exc!r}")
    return tally


def main() -> None:
    ap = argparse.ArgumentParser(description="AI plays online through your browser (you control matchmaking).")
    ap.add_argument("--client-url", default=_ENV.get("PS_CLIENT_URL", "https://play.pokemonshowdown.com"))
    ap.add_argument("--ckpt", default=None, help="battle net (default: .env VD_BATTLE_CKPT, else prod).")
    ap.add_argument("--tp-ckpt", default=None, help="TP net (default: .env VD_TP_CKPT, else prod).")
    ap.add_argument("--ai-team", default=None,
                    help="pin the AI team (default: .env VD_DEFAULT_TEAM as the random-fallback pin; "
                         "the team OPEN in the Teambuilder still wins when no pin is given).")
    ap.add_argument("--no-import", action="store_true", help="don't import pool teams into the tab.")
    ap.add_argument("--bench-note", default="online")
    ap.add_argument("--dry-run", action="store_true",
                    help="connect + login + import teams, then idle — the safe first live test.")
    ap.add_argument("--adapt-rules", action="store_true",
                    help="B-L1 serve-time pattern tilt (Wide-Guard streak → spread bias). Default OFF.")
    ap.add_argument("--dossier", action="store_true",
                    help="S1 L2b: warm-start unknown opp item/ability/moves from the per-opponent "
                         "dossier (cross-game; in-battle evidence always wins). Default OFF.")
    ap.add_argument("--account", type=int, default=int(os.environ.get("VD_ACCOUNT") or 1),
                    help="2026-10-02: which ladder account — 1 = PS_USERNAME / PS_PASSWORD, 2 = PS2_USERNAME / "
                         "PS2_PASSWORD. One bot process per account; both can run at once.")
    ap.add_argument("--control-port", type=int, default=None,
                    help="local control-panel port (ladder runs / challenges / auto-accept); 0 = off. "
                         "Default: 8777 for account 1, 8787 for account 2.")
    ap.add_argument("--panel-window", action="store_true",
                    help="also POP OPEN the standalone control-panel page in a browser. Default OFF: "
                         "Mission Control's 'Online bot' tab is the control UI (it proxies this "
                         "server), so the panel window is redundant. The panel URL is still logged.")
    args = ap.parse_args()

    global _AVATAR_KEY, _ACCOUNT_ID, _OWN_ACCOUNTS
    try:
        account = _ACC.load_account(_ENV, args.account)
    except ValueError as exc:
        raise SystemExit(f"[online] {exc}")
    username, password = account.username, account.password
    if args.control_port is None:
        args.control_port = account.panel_port
    _AVATAR_KEY = account.avatar_key
    _ACCOUNT_ID = account.userid
    _OWN_ACCOUNTS = {_ACC.load_account(_ENV, s).userid for s in _ACC.configured_slots(_ENV)}
    # per-account launch knobs (VD_BANDIT_PIN_2 …) beat the plain ones for this process
    for _k, _v in _ACC.knob_overrides(account.slot, lambda k: os.environ.get(k) or _ENV.get(k)).items():
        os.environ[_k] = _v
        print(f"[online] {account.label}: {_k}={_v} (from {_ACC.slot_key(_k, account.slot)})")
    print(f"[online] {account.label} — panel :{args.control_port}, bench rows stamped account={account.userid}")
    ckpt = Path(args.ckpt or _ENV.get("VD_BATTLE_CKPT") or DEFAULT_BC_CHECKPOINT)
    tp_ckpt = Path(args.tp_ckpt or _ENV.get("VD_TP_CKPT") or DEFAULT_TP_CHECKPOINT)
    for p in (ckpt, tp_ckpt):
        if not p.is_file():
            raise SystemExit(f"[online] checkpoint not found: {p}")
    # 2026-10-02 (USER: "the dashboard takes very long to load while the bot runs"): every decision is ONE small
    # CPU forward (~3 ms). torch's default pool (one thread per core) then SPINS between decisions — measured one
    # decision per 150 ms: 12 threads kept 10.8 cores busy, 1 thread 0.02, at the same 3.3 ms per decision. The bot
    # starved the box (Mission Control, the dashboard, its own Chromium), and two accounts would double it.
    _threads = max(1, _int_env("VD_TORCH_THREADS", 1))
    try:
        import torch
        torch.set_num_threads(_threads)
        print(f"[online] torch CPU threads: {_threads} (VD_TORCH_THREADS — more only spins idle cores)")
    except Exception as exc:
        print(f"[online] torch thread cap failed (non-fatal): {exc!r}")
    _tau = float(os.environ.get("VD_SERVE_TAU") or 0.0)
    if _tau > 0.0:
        print(f"[online] serve SAMPLING active: tau={_tau:g} "
              f"top_p={float(os.environ.get('VD_SERVE_TOP_P') or 1.0):g} (argmax when unset/0)")

    _use_proactor_loop()
    tally = None
    try:
        tally = asyncio.run(run(args, username, password, ckpt, tp_ckpt, account=account))
    except KeyboardInterrupt:
        print("\n[online] Ctrl-C — shutting down.")
    finally:
        logging.getLogger("poke_env").setLevel(logging.CRITICAL)
    if tally is not None:
        print(f"[online] session tally — AI {tally['ai']} / opp {tally['you']} / draws {tally['draw']}")


if __name__ == "__main__":
    main()

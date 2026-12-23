"""2026-10-06 network guards of the online bot (USER: "make sure these things never happen again"): the ad /
tracker blocking pattern, the first-connection retry, the login retry on a dropped connection, and the shutdown's
own browser close no longer reading as "the USER closed the window". Fakes only — no browser, no server."""
from __future__ import annotations

import asyncio
import inspect

import pytest

pytest.importorskip("poke_env")

from v_dance.online import bot as pob


# ── 1. only Showdown's own hosts load ────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("url", [
    "https://play.pokemonshowdown.com/", "https://play.pokemonshowdown.com/sprites/gen5/garchomp.png",
    "https://pokemonshowdown.com/news", "https://replay.pokemonshowdown.com/x.json",
    "https://play.pokemonshowdown.com/~~showdown/action.php?act=login", "https://sim3.psim.us/showdown/1/2/websocket",
    "http://localhost:8000/", "http://127.0.0.1:8000/x", "https://play.pokemonshowdown.com:443/data/pokedex.js",
])
def test_first_party_urls_are_never_blocked(url):
    assert not pob.third_party_pattern("https://play.pokemonshowdown.com").search(url), url


@pytest.mark.parametrize("url", [
    "https://securepubads.g.doubleclick.net/tag/js/gpt.js", "https://www.google-analytics.com/analytics.js",
    "https://transparency.peer-39.com/x", "https://api.b2c.com/y", "https://pokemonshowdown.com.evil.com/",
    "https://evilpokemonshowdown.com/", "https://cdn.example.com/pokemonshowdown.com/x.js",
    "http://ads.example.net:8080/z",
])
def test_ads_and_lookalikes_are_blocked(url):
    assert pob.third_party_pattern("https://play.pokemonshowdown.com").search(url), url


def test_a_custom_client_host_is_first_party():
    pat = pob.third_party_pattern("https://my-showdown.example.org")
    assert not pat.search("https://my-showdown.example.org/index.html")
    assert pat.search("https://other.example.org/")


def test_blocking_aborts_and_counts_through_the_context_route():
    class Req:
        def __init__(self, url):
            self.url = url

    class Route:
        def __init__(self, url):
            self.request, self.aborted = Req(url), False

        async def abort(self):
            self.aborted = True

    class Ctx:
        async def route(self, pattern, handler):
            self.pattern, self.handler = pattern, handler

    ctx, logs = Ctx(), []
    counts = asyncio.run(pob.block_third_party(ctx, "https://play.pokemonshowdown.com", log=logs.append))
    r = Route("https://securepubads.g.doubleclick.net/gpt.js")
    asyncio.run(ctx.handler(r))
    assert r.aborted and counts["n"] == 1 and counts["hosts"] == {"securepubads.g.doubleclick.net": 1}
    assert ctx.pattern.search(r.request.url) and not ctx.pattern.search("https://play.pokemonshowdown.com/")
    assert any("blocking ON" in x for x in logs)


# ── 2. the first connection retries; a dropped login re-opens ────────────────────────────────────────────────────────
class StartPage:
    def __init__(self, goto_fail=0, login_fail=0, live_after_fail=False, closed=False):
        self.goto_fail, self.gotos = goto_fail, 0
        self.login_fail, self.logins = login_fail, 0
        self.live_after_fail, self.closed, self.named = live_after_fail, closed, False

    async def goto(self, url, **_kw):
        self.gotos += 1
        if self.goto_fail > 0:
            self.goto_fail -= 1
            raise RuntimeError("Page.goto: net::ERR_NAME_NOT_RESOLVED at " + url)

    async def wait_for_function(self, js, arg=None, timeout=None):
        if "named" in js:
            if self.named:
                return True
            raise TimeoutError("not named")
        return True

    async def evaluate(self, js, arg=None):
        if "rename" in js:
            self.logins += 1
            if self.login_fail > 0:
                self.login_fail -= 1
            else:
                self.named = True
            return None
        if "readyState === 1" in js:
            return self.live_after_fail
        return None

    async def fill(self, *_a, **_k):
        pass

    async def click(self, *_a, **_k):
        pass

    def is_closed(self):
        return self.closed


def _no_sleep(waits):
    async def sleep(d):
        waits.append(d)
    return sleep


def test_the_first_connection_retries_with_backoff_then_connects():
    page, logs, waits = StartPage(goto_fail=2), [], []
    asyncio.run(pob._open_client(page, "https://play.pokemonshowdown.com", sleep=_no_sleep(waits), log=logs.append))
    assert page.gotos == 3 and waits == [5, 10]
    assert sum("could not connect to Showdown" in x for x in logs) == 2
    assert any("connected to Showdown on attempt 3/5" in x for x in logs)


def test_the_first_connection_gives_up_after_the_tries():
    page, waits = StartPage(goto_fail=99), []
    with pytest.raises(RuntimeError, match="ERR_NAME_NOT_RESOLVED"):
        asyncio.run(pob._open_client(page, "u", tries=3, sleep=_no_sleep(waits), log=lambda _m: None))
    assert page.gotos == 3 and waits == [5, 10]


def test_a_closed_browser_stops_the_retries_at_once():
    stop = asyncio.Event()
    stop.set()
    with pytest.raises(SystemExit):
        asyncio.run(pob._open_client(StartPage(), "u", stop=stop, sleep=_no_sleep([]), log=lambda _m: None))
    page = StartPage(goto_fail=5, closed=False)

    async def go():
        async def sleep(_d):
            page.closed = True                            # the USER closes the window during the wait
        await pob._open_client(page, "u", sleep=sleep, log=lambda _m: None)
    with pytest.raises(SystemExit):
        asyncio.run(go())
    assert page.gotos == 1


def test_a_connection_that_drops_before_the_login_is_reopened_and_the_login_retried():
    page, logs = StartPage(login_fail=1, live_after_fail=False), []
    ok = asyncio.run(pob._connect_and_login(page, "u", "VictoriousDancing", "pw", sleep=_no_sleep([]),
                                            log=logs.append))
    assert ok and page.gotos == 2 and page.logins == 2
    assert any("dropped before the login finished" in x for x in logs)


def test_a_login_failing_on_a_live_connection_goes_to_the_manual_wait_without_reconnecting():
    page = StartPage(login_fail=9, live_after_fail=True)
    ok = asyncio.run(pob._connect_and_login(page, "u", "VictoriousDancing", "pw", sleep=_no_sleep([]),
                                            log=lambda _m: None))
    assert ok is False and page.gotos == 1 and page.logins == 2      # scripted, then the manual path's own attempt


# ── 3. the shutdown's own close is not "the USER closed the window" ──────────────────────────────────────────────────
def test_the_bots_own_close_logs_nothing_once_stop_is_set():
    class Browser:
        def on(self, ev, fn):
            self.fn = fn

    b, stop, logs = Browser(), asyncio.Event(), []
    pob.stop_when_browser_closes(b, stop, logs.append)
    stop.set()                                            # run()'s finally sets it before browser.close()
    b.fn()
    assert logs == []
    b2, stop2, logs2 = Browser(), asyncio.Event(), []
    pob.stop_when_browser_closes(b2, stop2, logs2.append)
    b2.fn()                                               # the USER closing the window still reads as that
    assert logs2 and stop2.is_set()


def test_run_is_wired_to_the_guards():
    src = inspect.getsource(pob.run)
    assert "_connect_and_login(page, args.client_url, username, password, stop=stop)" in src
    assert "block_third_party(ctx, args.client_url)" in src and 'os.environ.get("VD_BLOCK_ADS", "1")' in src
    assert src.index("OUR close is not") < src.index("await browser.close()")

"""The API and pages, with stand-ins for the model, search and link fetcher (no model or network needed)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fnd.web import app as web_app
from fnd.web import safe_fetch
from fnd.web.app import MAX_BODY_BYTES, RateLimiter, create_app
from tests.test_web_analysis import Detector, Index, Match

STATIC = Path(web_app.__file__).parent / "static"


def client(**kwargs) -> TestClient:
    kwargs.setdefault("detector", Detector())
    kwargs.setdefault("index", Index([Match()]))
    kwargs.setdefault("results_provider", lambda: {"models": []})
    return TestClient(create_app(**kwargs))


def page(title: str = "A real headline about the city budget", text: str = "Body " * 30) -> safe_fetch.FetchedPage:
    return safe_fetch.FetchedPage("https://news.example/a", "news.example", title, text)


def test_health_and_results_and_pages_are_served() -> None:
    with client() as c:
        health = c.get("/api/health").json()
        assert health["model_ready"] and health["search_ready"] and health["status"] == "ok"
        assert c.get("/api/results").json() == {"models": []}
        for route in ("/", "/detector", "/results", "/how-it-works", "/about"):
            r = c.get(route)
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/html") and "<title>" in r.text
        assert c.get("/static/css/site.css").status_code == 200 and c.get("/nope").status_code == 404
        assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404


def test_analyze_returns_the_full_result() -> None:
    with client() as c:
        r = c.post("/api/analyze", json={"text": "this viral viral photo is a hoax"})
        body = r.json()
    assert r.status_code == 200 and body["verdict"] == "fake" and body["similar_claims"][0]["claim"] == "A similar claim"
    assert body["explanation"]["available"] and r.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("payload, status, code", [
    ({}, 422, "invalid_request"), ({"text": 5}, 422, "invalid_request"), ({"text": None}, 422, "invalid_request"), ({"url": "x"}, 422, "invalid_request"),
    ({"text": "a" * 5001}, 413, "text_too_long"), ({"text": "a" * 100_001}, 413, "too_large"),
])
def test_bad_text_requests_get_clear_errors(payload: dict, status: int, code: str) -> None:
    with client() as c:
        r = c.post("/api/analyze", json=payload)
    assert r.status_code == status and r.json()["error"]["code"] == code


def test_invalid_json_and_wrong_method_and_oversized_body() -> None:
    with client() as c:
        assert c.post("/api/analyze", content=b"{not json", headers={"content-type": "application/json"}).status_code == 422
        assert c.get("/api/analyze").status_code == 405
        r = c.post("/api/analyze", content=b"x" * (MAX_BODY_BYTES + 1), headers={"content-type": "application/json"})
        assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"


def test_empty_text_is_unsupported_not_an_error() -> None:
    with client() as c:
        body = c.post("/api/analyze", json={"text": "   "}).json()
    assert body["verdict"] == "unsupported" and body["note_code"] == "empty"


def test_the_users_text_is_echoed_only_as_json_data_and_never_logged(capsys: pytest.CaptureFixture[str]) -> None:
    attack = "<script>alert(1)</script> viral <img src=x onerror=alert(1)>"
    with client() as c:
        r = c.post("/api/analyze", json={"text": attack})
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/json") and r.headers["x-content-type-options"] == "nosniff"
    out = capsys.readouterr()
    assert "alert(1)" not in out.out + out.err


def test_link_flow_checks_the_title_and_reports_the_source() -> None:
    seen: list[str] = []

    def fetcher(url: str) -> safe_fetch.FetchedPage:
        seen.append(url)
        return page()

    with client(fetcher=fetcher) as c:
        body = c.post("/api/analyze-url", json={"url": "https://news.example/a"}).json()
    assert seen == ["https://news.example/a"] and body["source"] == {"url": "https://news.example/a", "host": "news.example", "title": "A real headline about the city budget", "analysed": "title"}
    assert body["cleaned_text"] == "A real headline about the city budget"


@pytest.mark.parametrize("raised, status, code", [(safe_fetch.UnsafeURL("blocked"), 400, "unsafe_url"), (safe_fetch.FetchError("down"), 502, "fetch_failed")])
def test_link_errors_are_mapped_and_messages_passed_on(raised: Exception, status: int, code: str) -> None:
    def fetcher(url: str) -> safe_fetch.FetchedPage:
        raise raised

    with client(fetcher=fetcher) as c:
        r = c.post("/api/analyze-url", json={"url": "http://x.example/"})
    assert r.status_code == status and r.json()["error"] == {"code": code, "message": str(raised)}


def test_the_real_fetcher_refuses_internal_addresses_through_the_api() -> None:
    with client() as c:
        for url in ("http://127.0.0.1/", "http://localhost/", "http://169.254.169.254/latest/meta-data/", "http://[::1]/", "file:///etc/passwd", "http://10.0.0.1:8080/"):
            r = c.post("/api/analyze-url", json={"url": url})
            assert r.status_code == 400 and r.json()["error"]["code"] == "unsafe_url", url


def test_missing_model_gives_503_but_the_site_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    import fnd.predict
    import fnd.retrieval

    def no_model(*a, **k):
        raise FileNotFoundError("weights not found")

    monkeypatch.setattr(fnd.predict, "Detector", no_model)
    monkeypatch.setattr(fnd.retrieval.FactCheckIndex, "load", classmethod(lambda cls, *a, **k: (_ for _ in ()).throw(FileNotFoundError("no index"))))
    with TestClient(create_app(results_provider=lambda: {})) as c:
        health = c.get("/api/health").json()
        assert health["status"] == "degraded" and not health["model_ready"] and "weights" in health["message"] and not health["search_ready"]
        for route, body in (("/api/analyze", {"text": "hello world again"}), ("/api/analyze-url", {"url": "https://a.example/"})):
            r = c.post(route, json=body)
            assert r.status_code == 503 and r.json()["error"]["code"] == "model_unavailable"
        assert c.get("/detector").status_code == 200


def test_rate_limit_blocks_after_the_allowed_number_and_says_when_to_retry() -> None:
    with client(limits={"/api/analyze": 3, "/api/analyze-url": 1}, fetcher=lambda u: page()) as c:
        codes = [c.post("/api/analyze", json={"text": "this viral viral photo is a hoax"}).status_code for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429]
        r = c.post("/api/analyze", json={"text": "x y z"})
        assert r.json()["error"]["code"] == "rate_limited" and int(r.headers["retry-after"]) >= 1
        assert [c.post("/api/analyze-url", json={"url": "https://a.example/"}).status_code for _ in range(2)] == [200, 429]
        assert c.get("/api/health").status_code == 200                      # other routes are not limited


def test_rate_limiter_window_and_keys() -> None:
    now = [0.0]
    limiter = RateLimiter(2, window=10, clock=lambda: now[0])
    assert limiter.check("a") is None and limiter.check("a") is None
    assert limiter.check("a") == pytest.approx(10) and limiter.check("b") is None
    now[0] = 9.9
    assert limiter.check("a") is not None
    now[0] = 10.1
    assert limiter.check("a") is None


def test_security_headers_on_every_kind_of_response() -> None:
    with client() as c:
        for r in (c.get("/"), c.get("/static/css/site.css"), c.get("/nope"), c.post("/api/analyze", json={}), c.get("/api/health")):
            assert "default-src 'self'" in r.headers["content-security-policy"] and "unsafe-inline" not in r.headers["content-security-policy"]
            assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY" and r.headers["referrer-policy"] == "no-referrer"


# ---- the front end, checked as text: the browser-side safety rules -------------------------------------------------------------------------

def test_pages_have_no_inline_scripts_styles_or_event_handlers() -> None:
    for html in STATIC.glob("*.html"):
        text = html.read_text(encoding="utf-8")
        assert not re.search(r"<script(?![^>]*\bsrc=)", text) and "<style" not in text and 'style="' not in text, html.name
        assert not re.search(r"\son[a-z]+\s*=", text), html.name
        assert 'lang="en"' in text and "<main" in text and 'class="skip"' in text, html.name


def test_scripts_never_parse_user_or_server_text_as_html() -> None:
    for js in (STATIC / "js").glob("*.js"):
        text = js.read_text(encoding="utf-8")
        for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", "setAttribute(\"on"):
            assert banned not in text, f"{js.name} uses {banned}"


def test_every_translation_key_used_in_a_page_exists_in_hindi_and_every_dynamic_key_in_both() -> None:
    i18n = (STATIC / "js" / "i18n.js").read_text(encoding="utf-8")
    hi_block = i18n[i18n.index("const HI = {"):i18n.index("const DYNAMIC")]
    used = set()
    for html in STATIC.glob("*.html"):
        used |= set(re.findall(r'data-i18n(?:-placeholder)?="([^"]+)"', html.read_text(encoding="utf-8")))
    missing = [k for k in sorted(used) if f'"{k}":' not in hi_block]
    assert not missing, f"no Hindi text for: {missing}"
    en_block, hi_dyn = i18n[i18n.index("en: {"):i18n.index("hi: {")], i18n[i18n.index("hi: {"):i18n.index("const KEY")]
    en_keys, hi_keys = set(re.findall(r'(?:^|,)\s*"([\w.]+)":', en_block, re.M)), set(re.findall(r'(?:^|,)\s*"([\w.]+)":', hi_dyn, re.M))
    assert en_keys == hi_keys, f"dynamic keys differ: {en_keys ^ hi_keys}"
    scripts = "".join((STATIC / "js" / n).read_text(encoding="utf-8") for n in ("detector.js", "results.js"))
    literal = {k for k in re.findall(r'\bt\("([\w.]+)"', scripts) if not k.endswith(".")}      # keys ending in "." are completed at run time (e.g. "v." + verdict)
    assert literal <= en_keys, f"keys used by scripts but not defined: {literal - en_keys}"

"""SSRF protection: no real network is used; names are resolved by a fake resolver and pages come from a mock transport."""

from __future__ import annotations

import httpx
import pytest

from fnd.web import safe_fetch as sf

PUBLIC = "93.184.216.34"


@pytest.mark.parametrize("address", [
    "127.0.0.1", "127.1.2.3", "10.0.0.5", "172.16.0.1", "172.31.255.255", "192.168.1.1", "169.254.169.254", "0.0.0.0", "100.64.0.1",
    "224.0.0.1", "240.0.0.1", "255.255.255.255", "::1", "::", "fe80::1", "fc00::1", "fd12:3456::1", "::ffff:127.0.0.1", "::ffff:10.0.0.1",
    "::ffff:169.254.169.254", "64:ff9b::7f00:1", "2002:7f00:1::", "ff02::1", "not-an-ip", "", "fe80::1%eth0",
])
def test_private_and_special_addresses_are_not_public(address: str) -> None:
    assert not sf.is_public_address(address)


@pytest.mark.parametrize("address", ["8.8.8.8", "93.184.216.34", "1.1.1.1", "2606:4700:4700::1111", "2001:4860:4860::8888"])
def test_ordinary_public_addresses_are_public(address: str) -> None:
    assert sf.is_public_address(address)


@pytest.mark.parametrize("url", [
    "", "   ", "ftp://example.com/x", "file:///etc/passwd", "javascript:alert(1)", "data:text/html,hi", "//example.com/x", "http://", "https:///path",
    "http://user:pass@example.com/", "http://example.com@evil.com/", "http://example.com:8080/", "http://example.com:22/", "https://example.com:80/",
    "http://localhost/", "http://LOCALHOST./", "http://app.localhost/", "http://printer.local/", "http://db.internal/", "http://intranet/", "http://router/",
    "http://exa mple.com/", "http://example.com/a\tb", "http://example.com\\@evil.com/", "http://exa\x00mple.com/", "http://" + "a" * 2100 + ".com/", "http://[::1/",
])
def test_bad_addresses_are_rejected_before_any_lookup(url: str) -> None:
    with pytest.raises(sf.UnsafeURL):
        sf.validate_url(url)


def test_good_addresses_are_split_correctly() -> None:
    assert sf.validate_url("https://Example.COM/a/b?x=1#frag") == ("https", "example.com", 443, "/a/b?x=1")
    assert sf.validate_url("http://example.com.") == ("http", "example.com", 80, "/")
    assert sf.validate_url("  https://example.com:443/  ")[2] == 443
    assert sf.validate_url("https://bücher.example/")[1] == "xn--bcher-kva.example"
    assert sf.validate_url("http://2130706433/")[1] == "2130706433"          # decimal form of 127.0.0.1: caught when resolved (see below)


def resolver_for(table: dict[str, list[str]]):
    def resolve(host: str, port: int) -> list[str]:
        if host not in table:
            raise sf.FetchError("That web address could not be found.")
        return table[host]
    return resolve


def page(html: str = "<html><title>t</title><body>x</body></html>", content_type: str = "text/html; charset=utf-8", status: int = 200) -> httpx.Response:
    return httpx.Response(status, headers={"content-type": content_type}, content=html.encode("utf-8"))


class Recorder:
    """A mock web: records every request and answers with `respond(request)`."""

    def __init__(self, respond) -> None:
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._handle)
        self._respond = respond

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._respond(request)


def test_connection_goes_to_the_checked_address_with_the_original_name_kept() -> None:
    web = Recorder(lambda r: page())
    sf.fetch_html("https://example.com/news?id=7", resolver_for({"example.com": [PUBLIC]}), web.transport)
    request = web.requests[0]
    assert request.url.host == PUBLIC and request.url.path == "/news" and request.url.query == b"id=7"
    assert request.headers["host"] == "example.com" and request.extensions["sni_hostname"] == "example.com"


def test_plain_http_sends_no_sni_extension_and_ipv6_addresses_are_bracketed() -> None:
    web = Recorder(lambda r: page())
    sf.fetch_html("http://example.com/", resolver_for({"example.com": ["2606:4700:4700::1111"]}), web.transport)
    assert "sni_hostname" not in web.requests[0].extensions and web.requests[0].url.host == "2606:4700:4700::1111"


@pytest.mark.parametrize("url, table", [
    ("http://evil.example/", {"evil.example": ["127.0.0.1"]}),
    ("http://evil.example/", {"evil.example": ["169.254.169.254"]}),
    ("http://evil.example/", {"evil.example": ["::1"]}),
    ("http://evil.example/", {"evil.example": ["::ffff:10.0.0.1"]}),
    ("http://evil.example/", {"evil.example": [PUBLIC, "10.0.0.1"]}),            # a single private answer among public ones is enough to refuse
    ("http://2130706433/", {"2130706433": ["127.0.0.1"]}),                        # decimal IP trick
    ("http://0x7f.1/", {"0x7f.1": ["127.0.0.1"]}),                                # hex IP trick
    ("http://[::1]/", {"::1": ["::1"]}),
])
def test_names_that_resolve_to_private_space_are_refused_without_any_request(url: str, table: dict) -> None:
    web = Recorder(lambda r: page())
    with pytest.raises(sf.UnsafeURL):
        sf.fetch_html(url, resolver_for(table), web.transport)
    assert web.requests == []


def test_redirects_are_followed_and_every_hop_is_checked() -> None:
    table = {"a.example": [PUBLIC], "b.example": ["8.8.8.8"], "evil.example": ["10.0.0.9"]}

    def respond(request: httpx.Request) -> httpx.Response:
        if request.headers["host"] == "a.example":
            return httpx.Response(302, headers={"location": "https://b.example/final"})
        return page("<html>ok</html>")

    web = Recorder(respond)
    final_url, _, body = sf.fetch_html("https://a.example/start", resolver_for(table), web.transport)
    assert final_url == "https://b.example/final" and "ok" in body and len(web.requests) == 2

    for bad_location in ("http://127.0.0.1/admin", "http://evil.example/", "file:///etc/passwd", "ftp://a.example/x", "http://a.example:9000/"):
        web = Recorder(lambda r, loc=bad_location: httpx.Response(302, headers={"location": loc}))
        with pytest.raises(sf.UnsafeURL):
            sf.fetch_html("https://a.example/start", resolver_for(table | {"127.0.0.1": ["127.0.0.1"]}), web.transport)
        assert len(web.requests) == 1                                              # the dangerous second hop was never requested


def test_relative_redirects_work_and_redirect_loops_stop() -> None:
    table = {"a.example": [PUBLIC]}
    web = Recorder(lambda r: httpx.Response(302, headers={"location": "/next"}) if r.url.path == "/" else page())
    assert sf.fetch_html("http://a.example/", resolver_for(table), web.transport)[0] == "http://a.example/next"
    loop = Recorder(lambda r: httpx.Response(301, headers={"location": "/again"}))
    with pytest.raises(sf.FetchError, match="too many"):
        sf.fetch_html("http://a.example/", resolver_for(table), loop.transport)
    assert len(loop.requests) == sf.MAX_REDIRECTS + 1
    with pytest.raises(sf.FetchError, match="without saying"):
        sf.fetch_html("http://a.example/", resolver_for(table), Recorder(lambda r: httpx.Response(302)).transport)


@pytest.mark.parametrize("response, message", [
    (lambda r: page(status=404), "status 404"),
    (lambda r: page(status=500), "status 500"),
    (lambda r: page(content_type="image/png"), "web page or plain text"),
    (lambda r: page(content_type="application/octet-stream"), "web page or plain text"),
    (lambda r: httpx.Response(200, content=b"x"), "web page or plain text"),
    (lambda r: httpx.Response(200, headers={"content-type": "text/html"}, content=b"x" * (sf.MAX_BYTES + 10)), "too large"),
])
def test_unusable_answers_are_refused_with_a_clear_message(response, message: str) -> None:
    with pytest.raises(sf.FetchError, match=message):
        sf.fetch_html("http://a.example/", resolver_for({"a.example": [PUBLIC]}), Recorder(response).transport)


def test_network_errors_become_friendly_errors() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    for handler, message in ((refuse, "could not be reached"), (slow, "too long")):
        with pytest.raises(sf.FetchError, match=message):
            sf.fetch_html("http://a.example/", resolver_for({"a.example": [PUBLIC]}), httpx.MockTransport(handler))
    with pytest.raises(sf.FetchError, match="could not be found"):
        sf.fetch_html("http://unknown.example/", resolver_for({}), httpx.MockTransport(refuse))


ARTICLE = """<html><head><title>Local council approves new budget for 2025</title></head><body>
<nav>Home | News | Contact</nav><article><h1>Local council approves new budget for 2025</h1>
<p>The city council voted on Monday evening to approve the annual budget after a debate that lasted nearly four hours.
Members said the plan increases spending on road repairs, public libraries and the municipal bus service.</p>
<p>Opposition members argued that the property tax increase would hurt small shop owners, while the mayor said the money
was needed to keep services running. The budget takes effect on the first of April and will be reviewed after six months.</p>
<p>Residents who attended the meeting were divided, with some applauding the decision and others promising to challenge it.</p>
</article><footer>Copyright</footer></body></html>"""


def test_read_page_returns_title_and_main_text() -> None:
    got = sf.read_page("https://news.example/budget", resolver_for({"news.example": [PUBLIC]}), Recorder(lambda r: page(ARTICLE)).transport)
    assert got.title == "Local council approves new budget for 2025" and got.host == "news.example"
    assert "annual budget" in got.text and "Copyright" not in got.text and "Home | News" not in got.text


def test_read_page_handles_plain_text_and_empty_pages() -> None:
    table = {"a.example": [PUBLIC]}
    plain = sf.read_page("http://a.example/t", resolver_for(table), Recorder(lambda r: page("Some   plain\n text here", "text/plain")).transport)
    assert plain.text == "Some plain text here" and plain.title == ""
    with pytest.raises(sf.FetchError, match="No readable text"):
        sf.read_page("http://a.example/", resolver_for(table), Recorder(lambda r: page("<html><body></body></html>")).transport)


def test_environment_proxies_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    web = Recorder(lambda r: page())
    sf.fetch_html("http://a.example/", resolver_for({"a.example": [PUBLIC]}), web.transport)
    assert web.requests and web.requests[0].url.host == PUBLIC

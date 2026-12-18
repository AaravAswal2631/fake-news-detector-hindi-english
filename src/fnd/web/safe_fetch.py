"""Fetch a web page for the user without letting the server be used to reach private networks (SSRF protection).

The danger: if the server fetches any address a visitor types, a visitor can make it request things only the server
can reach (http://localhost:..., a router, a cloud "metadata" address such as 169.254.169.254) and read the answer.

What this module does about it:
  * only http and https, only ports 80 and 443, no user:password in the address, no odd characters;
  * the host name is resolved HERE and every resulting address must be a public one (not private, loopback, link-local,
    multicast, reserved, "this network", carrier-grade NAT, or an IPv6 address that wraps one of those);
  * the connection goes to the address we checked, not to the name again (otherwise a hostile DNS server could answer
    "public" to our check and "127.0.0.1" to the connection: "DNS rebinding"); the original name is still sent as
    the Host header and for the TLS certificate check;
  * redirects are followed by hand, at most 3, and every hop is checked again;
  * the download is cut off at 2 MB and 8 seconds per request (15 seconds in all), and only HTML or plain text is accepted;
  * proxies from the environment are ignored (they would bypass the checks).
"""

from __future__ import annotations

import ipaddress
import re
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx
import trafilatura

MAX_URL_LENGTH = 2000
MAX_BYTES = 2_000_000
MAX_REDIRECTS = 3
REQUEST_TIMEOUT = 8.0
TOTAL_TIMEOUT = 15.0
ALLOWED_PORTS = {"http": 80, "https": 443}
ALLOWED_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
USER_AGENT = "Mozilla/5.0 (compatible; FakeNewsDetectorDemo/0.1; student project)"
_BAD_CHARS = re.compile(r"[\s\x00-\x1f\x7f\\]")
_LOCAL_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home", ".corp", ".intranet")

Resolver = Callable[[str, int], list[str]]


class UnsafeURL(ValueError):
    """The address is not allowed. The message is safe to show to the user."""


class FetchError(RuntimeError):
    """The page could not be fetched or read. The message is safe to show to the user."""


@dataclass(frozen=True)
class FetchedPage:
    """What we got from a link."""

    final_url: str
    host: str
    title: str
    text: str


def is_public_address(address: str) -> bool:
    """True only for ordinary public internet addresses (IPv4 or IPv6)."""
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = [ip.ipv4_mapped, ip.sixtofour, ip.teredo[1] if ip.teredo else None]
        if any(e is not None and not is_public_address(str(e)) for e in embedded):
            return False
        if ip in ipaddress.ip_network("64:ff9b::/96") or ip in ipaddress.ip_network("::/96"):    # NAT64 and deprecated IPv4-compatible forms
            return False
    return bool(ip.is_global and not (ip.is_multicast or ip.is_loopback or ip.is_link_local or ip.is_private or ip.is_reserved or ip.is_unspecified))


def validate_url(url: str) -> tuple[str, str, int, str]:
    """Check the address itself. Returns (scheme, host, port, path-and-query). Raises UnsafeURL."""
    if not isinstance(url, str) or not url.strip():
        raise UnsafeURL("Please enter a web address.")
    url = url.strip()
    if len(url) > MAX_URL_LENGTH:
        raise UnsafeURL("That web address is too long.")
    if _BAD_CHARS.search(url):
        raise UnsafeURL("The web address contains characters that are not allowed.")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise UnsafeURL("That does not look like a valid web address.") from None
    if parts.scheme not in ALLOWED_PORTS:
        raise UnsafeURL("Only http:// and https:// addresses are supported.")
    if "@" in parts.netloc:
        raise UnsafeURL("Addresses with a user name or password are not allowed.")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise UnsafeURL("That does not look like a valid web address.")
    if port is not None and port != ALLOWED_PORTS[parts.scheme]:
        raise UnsafeURL("Only the standard web ports (80 and 443) are allowed.")
    single_label_name = "." not in host and ":" not in host and not host.isdigit()      # "router", "intranet" ... (a bare number is checked after resolving)
    if host == "localhost" or host.endswith(_LOCAL_SUFFIXES) or single_label_name:
        raise UnsafeURL("Addresses of this computer or of a private network are not allowed.")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise UnsafeURL("That does not look like a valid web address.") from None
    path = parts.path or "/"
    return parts.scheme, host, ALLOWED_PORTS[parts.scheme], path + (f"?{parts.query}" if parts.query else "")


def system_resolver(host: str, port: int) -> list[str]:
    """Ask the operating system for the addresses of `host`."""
    try:
        info = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError):
        raise FetchError("That web address could not be found.") from None
    return list(dict.fromkeys(item[4][0] for item in info))


def resolve_public(host: str, port: int, resolver: Resolver) -> list[str]:
    """All addresses of `host`; raises UnsafeURL unless every one of them is public."""
    addresses = resolver(host, port)
    if not addresses:
        raise FetchError("That web address could not be found.")
    if not all(is_public_address(a) for a in addresses):
        raise UnsafeURL("Addresses of this computer or of a private network are not allowed.")
    return addresses


def _target(scheme: str, address: str, path: str) -> str:
    return f"{scheme}://[{address}]{path}" if ":" in address else f"{scheme}://{address}{path}"


def fetch_html(url: str, resolver: Resolver | None = None, transport: httpx.BaseTransport | None = None) -> tuple[str, str, str]:
    """Download one page safely. Returns (final_url, content_type, body text). Raises UnsafeURL or FetchError.

    `resolver` and `transport` exist so that tests can run without a network.
    """
    resolver = resolver or system_resolver
    started = time.monotonic()
    with httpx.Client(transport=transport, follow_redirects=False, trust_env=False, timeout=REQUEST_TIMEOUT, http2=False) as client:
        for _ in range(MAX_REDIRECTS + 1):
            scheme, host, port, path = validate_url(url)
            address = resolve_public(host, port, resolver)[0]                 # all addresses were checked; we connect to the first
            headers = {"Host": host, "User-Agent": USER_AGENT, "Accept": "text/html,text/plain;q=0.9", "Accept-Encoding": "identity"}
            extensions = {"sni_hostname": host} if scheme == "https" else {}
            try:
                with client.stream("GET", _target(scheme, address, path), headers=headers, extensions=extensions) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        location = response.headers.get("location")
                        if not location:
                            raise FetchError("The page redirected without saying where.")
                        url = urljoin(url, location)
                        continue
                    if response.status_code != 200:
                        raise FetchError(f"The website answered with an error (status {response.status_code}).")
                    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if content_type not in ALLOWED_TYPES:
                        raise FetchError("The link does not lead to a web page or plain text.")
                    chunks, size = [], 0
                    for chunk in response.iter_bytes():
                        size += len(chunk)
                        if size > MAX_BYTES:
                            raise FetchError("The page is too large (over 2 MB).")
                        if time.monotonic() - started > TOTAL_TIMEOUT:
                            raise FetchError("The website took too long to answer.")
                        chunks.append(chunk)
                    body = b"".join(chunks).decode(response.encoding or "utf-8", errors="replace")
                    return url, content_type, body
            except httpx.TimeoutException:
                raise FetchError("The website took too long to answer.") from None
            except httpx.HTTPError:
                raise FetchError("The website could not be reached.") from None
    raise FetchError("The link redirects too many times.")


def read_page(url: str, resolver: Resolver | None = None, transport: httpx.BaseTransport | None = None) -> FetchedPage:
    """Fetch a link and pull out its title and main text. Raises UnsafeURL or FetchError."""
    final_url, content_type, body = fetch_html(url, resolver, transport)
    host = urlsplit(final_url).hostname or ""
    if content_type == "text/plain":
        text = re.sub(r"\s+", " ", body).strip()
        return FetchedPage(final_url, host, "", text)
    meta = trafilatura.extract_metadata(body)
    title = re.sub(r"\s+", " ", (getattr(meta, "title", None) or "")).strip()
    text = trafilatura.extract(body, include_comments=False, include_tables=False, favor_precision=True) or ""
    text = re.sub(r"\s+", " ", text).strip()
    if not title and not text:
        raise FetchError("No readable text was found on that page.")
    return FetchedPage(final_url, host, title, text)

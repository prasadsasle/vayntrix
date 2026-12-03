"""Source checker: fetch a cited page and test whether the quoted text really appears in it.
Safety: only http(s); every hop (incl. redirects) is resolved and refused if it points to a private/loopback address."""
import asyncio
import html
import ipaddress
import re
import socket
from urllib.parse import urljoin, urlparse

import httpx
from rapidfuzz import fuzz

from . import config

MAX_BYTES = 1_500_000
MAX_TEXT = 300_000


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9% .]+", " ", s.lower())).strip()


def _html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    return html.unescape(raw)


def _host_is_public(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    return True


async def _guard(url: str):
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return "only http(s) URLs are allowed"
    if not config.ALLOW_PRIVATE_FETCH and not await asyncio.to_thread(_host_is_public, p.hostname):
        return "address is not publicly reachable or is blocked"
    return None


async def check_source(url: str, quote: str, timeout: float = 8.0) -> dict:
    """Returns {status: verified|quote_not_found|unreachable|blocked|quote_too_short, score, detail}."""
    quote = (quote or "").strip()
    if len(quote) < 20:
        return {"status": "quote_too_short", "score": 0, "detail": "a quote of at least 20 characters is required"}
    cur = url
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False,
                                     headers={"User-Agent": "VAYNTRIX-source-checker/1.0"}) as client:
            for _ in range(4):
                bad = await _guard(cur)
                if bad:
                    return {"status": "blocked", "score": 0, "detail": bad}
                async with client.stream("GET", cur) as r:
                    if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
                        cur = urljoin(cur, r.headers["location"])
                        continue
                    if r.status_code != 200:
                        return {"status": "unreachable", "score": 0, "detail": f"HTTP {r.status_code}"}
                    ctype = r.headers.get("content-type", "")
                    if not any(t in ctype for t in ("text", "json", "xml")):
                        return {"status": "unreachable", "score": 0, "detail": f"unsupported content type {ctype}"}
                    buf = b""
                    async for chunk in r.aiter_bytes():
                        buf += chunk
                        if len(buf) > MAX_BYTES:
                            break
                    text = buf.decode(r.encoding or "utf-8", errors="ignore")
                    break
            else:
                return {"status": "unreachable", "score": 0, "detail": "too many redirects"}
    except Exception as e:   # network errors, timeouts, DNS
        return {"status": "unreachable", "score": 0, "detail": type(e).__name__}
    page = _norm(_html_to_text(text))[:MAX_TEXT]
    q = _norm(quote)
    if q in page:
        return {"status": "verified", "score": 100, "detail": "exact quote found"}
    score = fuzz.partial_ratio(q, page)
    if score >= 90:
        return {"status": "verified", "score": round(score), "detail": f"near-exact quote found (match {score:.0f}%)"}
    return {"status": "quote_not_found", "score": round(score), "detail": f"best match only {score:.0f}%"}

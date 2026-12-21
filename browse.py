"""Render a bounded set of company pages and preserve attributable DOM evidence."""

import asyncio
import hashlib
import json
import re
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cache
from math import isfinite
from pathlib import Path
from time import monotonic, perf_counter
from typing import Literal
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit

from playwright.async_api import Error as BrowserError
from playwright.async_api import TimeoutError as BrowserTimeout
from playwright.async_api import async_playwright
from pydantic import BaseModel, Field, computed_field

from navigation import (
    FirstPartyProxy,
    UnsafeDestination,
    first_party,
    normalize_url,
    redirect_target,
    registered_domain,
)

MAX_PAGES = 6
_DOM_EVIDENCE = Path(__file__).with_name("evidence.js")
_AGENT = "LeadEnrichmentAgent"
_REDIRECTS = {301, 302, 303, 307, 308}
_TRANSIENT_HTTP = {408, 500, 502, 503, 504}
_TRANSIENT_NETWORK = re.compile(r"ERR_(?:TIMED_OUT|CONNECTION_RESET|CONNECTION_CLOSED)")
_CHALLENGE_TITLE = re.compile(
    r"(?:just a moment|attention required!?\s*\|\s*cloudflare|verify (?:that )?you are human|security check|access denied|request blocked)[.!…]*",
    re.I,
)
_CATEGORIES = {
    "company": (100, r"about(?: [\w]+)?|our story|company|who we are|investors?"),
    "team": (
        96,
        r"(?:meet (?:the|our) |our |company )?(?:team|leadership|people|executives|founders)",
    ),
    "contact": (
        90,
        r"contact(?: us| sales| support)?|support(?: center)?|help(?: center)?|sales",
    ),
    "press": (
        94,
        r"(?:press|media) (?:kit|kits|information|resources)|pressroom|newsroom",
    ),
    "product": (
        65,
        r"products?|platform|solutions?|customers?|customer stories|testimonials",
    ),
    "reference": (55, r"docs|documentation|pricing(?: and [\w ]+)?"),
}
_SKIP_PATH = re.compile(
    r"(?:^|/)(?:blog|changelog|news|events|legal|privacy|terms(?:-of-service)?|login|register|sign-?in|sign-?up|auth|jobs|careers)(?:/|$)"
    r"|\.(?:pdf|zip|jpe?g|png|svg|webp|mp4|css|js|xml)$",
    re.IGNORECASE,
)


class DiscoveredLink(BaseModel):
    url: str
    text: str
    source_url: str
    kind: Literal["first_party", "external", "mailto", "linkedin"]
    in_navigation: bool


class EvidenceBlock(BaseModel):
    id: str
    source_url: str
    section_heading: str | None
    heading_hierarchy: list[str]
    context_kind: Literal["section", "card"]
    context_label: str
    text: str
    links: list[DiscoveredLink]


class PageSnapshot(BaseModel):
    requested_url: str
    source_url: str
    title: str
    status_code: int
    evidence: list[EvidenceBlock]
    discovered_links: list[DiscoveredLink]


class CrawlFailure(BaseModel):
    url: str | None = None
    kind: str
    message: str
    status_code: int | None = None
    retryable: bool = False


class PageAttempt(BaseModel):
    url: str
    reason: str
    attempt: int
    outcome: Literal["started", "success", "failed"] = "started"


class NavigationDecision(BaseModel):
    selected_url: str | None
    eligible_count: int
    ordered: list[tuple[str, str, int]]
    rejected: list[tuple[str, str]]


class DomainResult(BaseModel):
    domain: str
    status: Literal["complete", "partial", "failed"] = "failed"
    stop_reason: str = "no_candidates"
    duration_seconds: float = 0
    attempts: list[PageAttempt] = Field(default_factory=list)
    navigation_decisions: list[NavigationDecision] = Field(default_factory=list)
    pages: list[PageSnapshot] = Field(default_factory=list)
    discovered_links: list[DiscoveredLink] = Field(default_factory=list)
    errors: list[CrawlFailure] = Field(default_factory=list)
    component_seconds: dict[str, float] | None = None
    duplicate_candidates: set[str] | None = None
    duplicate_content_retrievals: int = 0

    @computed_field
    @property
    def pages_attempted(self) -> int:
        return len({attempt.url for attempt in self.attempts})

    @computed_field
    @property
    def pages_successful(self) -> int:
        return len(self.pages)

    @computed_field
    @property
    def evidence_blocks(self) -> int:
        return sum(len(page.evidence) for page in self.pages)


@dataclass(frozen=True)
class CrawlSettings:
    max_pages: int = MAX_PAGES
    timeout_ms: int = 30_000
    deadline_seconds: float = 120

    def __post_init__(self) -> None:
        if (
            not 1 <= self.max_pages <= MAX_PAGES
            or self.timeout_ms <= 0
            or not isfinite(self.deadline_seconds)
            or self.deadline_seconds <= 0
        ):
            raise ValueError("Expected 1–6 pages and positive time limits")


class PageFailure(Exception):
    def __init__(self, kind: str, message: str, *, status=None, retryable=False):
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.retryable = retryable


@cache
def _extractor() -> str:
    return _DOM_EVIDENCE.read_text(encoding="utf-8")


def _link(raw: dict, source: str, domain: str) -> DiscoveredLink | None:
    value = raw["url"]
    try:
        if value.lower().startswith("mailto:"):
            if re.search(r"[\x00-\x20\x7f]|%0[ad]", value, re.IGNORECASE):
                return None
            url = "mailto:" + value[7:].split("#", 1)[0]
            kind = "mailto"
        else:
            url = normalize_url(value, source)
            host = urlsplit(url).hostname
            if registered_domain(host) == "linkedin.com":
                kind = "linkedin"
            else:
                kind = "first_party" if first_party(url, domain) else "external"
    except (UnicodeError, ValueError):
        return None
    return DiscoveredLink(
        url=url,
        text=raw["text"],
        source_url=source,
        kind=kind,
        in_navigation=raw["in_navigation"],
    )


def _candidate(link: DiscoveredLink) -> tuple[int, str]:
    if link.kind != "first_party":
        return 0, ""
    parts = urlsplit(link.url)
    if _SKIP_PATH.search(parts.path):
        return 0, ""
    subdomain = parts.hostname.removesuffix(registered_domain(parts.hostname)).rstrip(
        "."
    )
    path = [segment for segment in unquote(parts.path).strip("/").split("/") if segment]
    if not path and not subdomain:
        return 0, ""

    def semantic(value):
        words = re.sub(r"[\W_]+", " ", value).strip().lower()
        for category, (score, pattern) in _CATEGORIES.items():
            if re.fullmatch(pattern, words):
                if words in {"platform", "product", "products"}:
                    score += 8
                return score + 6 * (words in {"contact", "contact us"}), category
        return 0, ""

    # Prefer the page's own path segment or concise anchor label over an ancestor folder.
    score, category = semantic(path[-1] if path else subdomain.split(".")[0])
    if score:
        score += 8
    elif (label_score := semantic(link.text))[0]:
        score, category = label_score
    elif (
        len(path) >= 2
        and re.fullmatch(r"press|media|newsroom", path[-2], re.I)
        and re.fullmatch(r"information|assets|kit|resources", path[-1], re.I)
    ):
        score, category = _CATEGORIES["press"][0], "press"
    else:
        for segment in reversed(path[:-1]):
            score, category = semantic(segment)
            if category == "product":
                score -= 12
                break
        if category != "product":
            return (18, "other") if path and link.in_navigation else (0, "")
    return score + 4 * link.in_navigation - min(10, max(0, len(path) - 1) * 2), category


def locale_route(url: str) -> str | None:
    parts = urlsplit(url)
    prefix, _, remainder = parts.path.lstrip("/").partition("/")
    if re.fullmatch(r"[a-z]{2,3}-[a-z]{2}", prefix, re.I):
        return page_key(parts._replace(path="/" + remainder).geturl())
    return None


def _navigation_score(link, covered, known, final_slot):
    score, category = _candidate(link)
    novelty = category not in covered
    priority = (
        (1 + (category in {"company", "team", "contact", "press"})) * 1000
        if final_slot and novelty and category != "other"
        else 0
    )
    penalty = 38 if locale_route(link.url) in known else 0
    return priority + score + 27 * novelty - penalty, category


def rank_links(links, seen: set[str], covered: set[str], *, final_slot: bool = False):
    pool = [link for link in links if _candidate(link)[0]]
    known = seen | {page_key(link.url) for link in pool}
    unseen = [link for link in pool if page_key(link.url) not in seen]
    recognized = [link for link in unseen if _candidate(link)[1] != "other"]
    return sorted(
        recognized or unseen,
        key=lambda link: (
            -_navigation_score(link, covered, known, final_slot)[0],
            link.url,
        ),
    )


def navigation_decision(ordered, links, seen) -> NavigationDecision:
    def sanitized(url):
        parts = urlsplit(url)
        query = urlencode(
            [
                (
                    key,
                    value
                    if key.casefold() in {"page", "p", "lang", "locale"}
                    and re.fullmatch(r"[a-zA-Z0-9-]{1,12}", value)
                    else "redacted",
                )
                for key, value in parse_qsl(parts.query, keep_blank_values=True)
            ]
        )
        return parts._replace(query=query).geturl()

    ranked = {url for url, _, _ in ordered}
    rejected = list(
        dict.fromkeys(
            (
                sanitized(link.url),
                "already_seen" if page_key(link.url) in seen else "excluded_by_ranking",
            )
            for link in links
            if (
                link.kind == "first_party"
                and link.url not in ranked
                and first_party(
                    link.url,
                    registered_domain(urlsplit(link.source_url).hostname or ""),
                )
            )
        )
    )[:16]
    return NavigationDecision(
        selected_url=sanitized(ordered[0][0]) if ordered else None,
        eligible_count=len(ordered),
        ordered=[
            (sanitized(url), category, score) for url, category, score in ordered[:24]
        ],
        rejected=rejected,
    )


def _collect_links(raw_links, source: str, domain: str) -> list[DiscoveredLink]:
    unique = {}
    for raw in raw_links:
        link = _link(raw, source, domain)
        if link is None:
            continue
        current = unique.get(link.url)
        if current is None or (
            _candidate(link)[0],
            link.in_navigation,
            bool(link.text),
        ) > (_candidate(current)[0], current.in_navigation, bool(current.text)):
            unique[link.url] = link
    return list(unique.values())


def snapshot_from_dom(
    raw: dict, requested: str, source: str, title: str, status: int, domain: str
):
    if _CHALLENGE_TITLE.fullmatch(title.strip()):
        raise PageFailure(
            "challenge", "The site presented an access challenge", status=status
        )
    ranked = []
    for block in raw["blocks"]:
        links = _collect_links(block["links"], source, domain)
        text = block["text"]
        contact_links = any(link.kind in {"mailto", "linkedin"} for link in links)
        if not text and not contact_links:
            continue
        if (
            block.get("is_footer")
            and not contact_links
            and not re.search(
                r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+?\d[\d.() -]{7,}\d)",
                text,
                re.IGNORECASE,
            )
        ):
            continue
        headings = block["headings"]
        outline = " ".join([*headings, block["context_label"]])
        importance = sum(
            weight
            for weight, pattern in (
                (
                    5,
                    r"\b(investors?|testimonials?|customers?|leadership|team|contact|support)\b",
                ),
                (3, r"\b(founder|chief|ceo|cto|advisor|backed by|partners)\b"),
                (1, r"\b(company|product|about)\b"),
            )
            if re.search(pattern, f"{outline} {text[:450]}", re.IGNORECASE)
        )
        importance += 4 * any(link.kind in {"mailto", "linkedin"} for link in links)
        fields = {
            "source_url": source,
            "section_heading": headings[-1] if headings else None,
            "heading_hierarchy": headings,
            "context_kind": block["context_kind"],
            "context_label": block["context_label"],
            "text": text[:2400],
        }
        identifier = hashlib.sha256(
            json.dumps(
                {**fields, "links": sorted((link.url, link.text) for link in links)},
                sort_keys=True,
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        ranked.append((importance, EvidenceBlock(id=identifier, links=links, **fields)))
    evidence = {}
    for _, block in sorted(ranked, key=lambda pair: -pair[0]):
        evidence.setdefault(block.id, block)
    return PageSnapshot(
        requested_url=requested,
        source_url=source,
        title=title,
        status_code=status,
        evidence=list(evidence.values())[:100],
        discovered_links=_collect_links(raw["links"], source, domain),
    )


def robots_allows(content: str, url: str) -> bool:
    """Evaluate matching robots groups and the longest matching path rule."""
    groups: list[tuple[list[str], list[tuple[str, str]]]] = []
    agents, rules = [], []
    has_directive = False
    for line in content.splitlines():
        field, _, value = line.partition("#")[0].partition(":")
        field, value = field.strip().lower(), value.strip()
        if field == "user-agent":
            if has_directive:
                groups.append((agents, rules))
                agents, rules, has_directive = [], [], False
            agents.append(value.lower())
        elif agents and field in {"allow", "disallow"}:
            has_directive = True
            if value:
                rules.append((field, value))
    groups.append((agents, rules))
    exact = [
        rule for agents, group in groups if _AGENT.lower() in agents for rule in group
    ]
    selected = (
        exact
        if any(_AGENT.lower() in agents for agents, _ in groups)
        else [rule for agents, group in groups if "*" in agents for rule in group]
    )
    parts = urlsplit(url)
    path = parts.path + (f"?{parts.query}" if parts.query else "")

    # Robots compares percent-encoded unreserved characters in decoded form.
    def canonical(value):
        def decode(match):
            char = chr(int(match[0][1:], 16))
            return char if re.fullmatch(r"[a-zA-Z0-9._~-]", char) else match[0].upper()

        return re.sub(r"%[0-9a-fA-F]{2}", decode, quote(value, safe="/:?&=%*+$[]"))

    matches = []
    path = canonical(path)
    for field, rule in selected:
        rule = canonical(rule)
        pattern = rule.removesuffix("$").replace("[", "[[]").replace("?", "[?]")
        if fnmatchcase(path, pattern + ("" if rule.endswith("$") else "*")):
            matches.append(
                (len(rule.replace("*", "").removesuffix("$")), field == "allow")
            )
    return max(matches, default=(0, True))[1]


class Robots:
    def __init__(self, request, domain: str, timeout_ms: int):
        self.request = request
        self.domain = domain
        self.timeout_ms = min(timeout_ms, 5000)
        self.policies: dict[str, str] = {}

    async def check(self, url: str) -> None:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self.policies:
            self.policies[origin] = await self._load(origin + "/robots.txt")
        if not robots_allows(self.policies[origin], url):
            raise PageFailure("robots", "Navigation disallowed by robots.txt")

    async def _load(self, url: str) -> str:
        for _ in range(6):
            response = await self.request.get(
                url,
                max_redirects=0,
                timeout=self.timeout_ms,
                headers={"User-Agent": _AGENT},
            )
            try:
                status = response.status
                if status in _REDIRECTS and (
                    location := response.headers.get("location")
                ):
                    url = redirect_target(url, location, self.domain)
                elif status == 200:
                    content_type = response.headers.get("content-type", "")
                    if "html" in content_type:
                        return ""
                    return (await response.text())[:512_000]
                elif status in {404, 410}:
                    return ""
                else:
                    raise PageFailure(
                        "robots",
                        f"robots.txt returned HTTP {status}",
                        status=status,
                        retryable=status in _TRANSIENT_HTTP,
                    )
            finally:
                await response.dispose()
        raise PageFailure("robots", "robots.txt redirect limit reached")


def page_key(url: str) -> str:
    parts = urlsplit(normalize_url(url))
    host = parts.netloc
    if host == f"www.{registered_domain(host)}":
        host = host[4:]
    return parts._replace(netloc=host, path=parts.path.rstrip("/") or "/").geturl()


def page_fingerprint(page: PageSnapshot) -> str | None:
    if sum(len(block.text) for block in page.evidence) < 200:
        return None
    blocks = [
        (
            block.heading_hierarchy,
            block.context_label,
            block.context_kind,
            block.text,
            sorted((link.kind, link.url, link.text) for link in block.links),
        )
        for block in page.evidence
    ]
    links = sorted({(link.kind, link.url, link.text) for link in page.discovered_links})
    return hashlib.sha256(
        json.dumps(
            [urlsplit(page.source_url).hostname, blocks, links], ensure_ascii=False
        ).encode()
    ).hexdigest()


@contextmanager
def _measure(metrics: dict[str, float], key: str):
    started = perf_counter()
    try:
        yield
    finally:
        metrics[key] = metrics.get(key, 0.0) + perf_counter() - started


def page_history(result: DomainResult) -> set[str]:
    urls = [
        *(attempt.url for attempt in result.attempts),
        *(
            url
            for page in result.pages
            for url in (page.requested_url, page.source_url)
        ),
    ]
    keys = set()
    for url in urls:
        try:
            keys.add(page_key(url))
        except (UnicodeError, ValueError):
            continue
    return keys


class RenderedSite:
    def __init__(self, context, proxy: FirstPartyProxy, timeout_ms: int):
        self.context = context
        self.proxy = proxy
        self.domain = proxy.domain
        self.timeout_ms = timeout_ms
        self.robots = Robots(context.request, proxy.domain, timeout_ms)
        self.page = None
        self.expected = ""
        self.prior_pages: set[str] = set()
        self.profile_metadata = False
        self.component_seconds: dict[str, float] = {}
        self.duplicate_candidates: set[str] = set()

    async def prepare(self) -> None:
        await self.context.route("**/*", self._route)
        await self.context.route_web_socket("**/*", lambda websocket: websocket.close())

    async def _route(self, route) -> None:
        request = route.request
        allowed = request.method in {"GET", "HEAD"} and first_party(
            request.url, self.domain
        )
        if allowed and request.is_navigation_request():
            try:
                allowed = (
                    self.page is not None
                    and request.frame == self.page.main_frame
                    and (
                        normalize_url(request.url) == self.expected
                        or request.redirected_from is not None
                    )
                )
            except BrowserError:
                allowed = False
        if allowed:
            await route.continue_()
        else:
            await route.abort("blockedbyclient")

    async def read(self, url: str) -> PageSnapshot:
        try:
            return await self._read(url)
        except UnsafeDestination as exc:
            raise PageFailure("blocked_destination", str(exc)) from exc
        except BrowserTimeout as exc:
            raise PageFailure(
                "timeout", "Browser request or navigation timed out", retryable=True
            ) from exc
        except BrowserError as exc:
            # Playwright call logs can include request headers and URLs.
            code = re.search(r"ERR_[A-Z0-9_]+", str(exc))
            error = code[0] if code else "Browser request or rendering failed"
            denied = self.proxy.denied.get(urlsplit(url).hostname)
            if denied and code and code[0] == "ERR_SOCKS_CONNECTION_FAILED":
                raise PageFailure("blocked_destination", denied) from exc
            raise PageFailure(
                "browser", error, retryable=bool(_TRANSIENT_NETWORK.fullmatch(error))
            ) from exc

    async def _read(self, url: str) -> PageSnapshot:
        await self.robots.check(url)
        page = await self.context.new_page()
        self.page, self.expected = page, url
        failure = None
        redirects = 0

        async def check_redirect(event):
            nonlocal failure, redirects
            request_id = {"requestId": event["requestId"]}
            status = event.get("responseStatusCode")
            if status in _REDIRECTS:
                locations = [
                    header["value"]
                    for header in event.get("responseHeaders", [])
                    if header["name"].lower() == "location"
                ]
                source_url = event["request"]["url"]
                try:
                    redirects += 1
                    if redirects > 5 or len(locations) != 1:
                        raise UnsafeDestination(
                            "Invalid or excessive document redirects"
                        )
                    target = redirect_target(source_url, locations[0], self.domain)
                    if page_key(target) in self.prior_pages:
                        self.duplicate_candidates.add(target)
                        raise UnsafeDestination(
                            "Redirect destination was already collected or attempted"
                        )
                    await self.robots.check(target)
                    self.expected = normalize_url(target)
                except UnsafeDestination as exc:
                    failure = PageFailure("blocked_redirect", str(exc), status=status)
                except PageFailure as exc:
                    failure = exc
                except BrowserError:
                    failure = PageFailure(
                        "robots", "Unable to validate robots.txt for redirect target"
                    )
            try:
                if failure is not None:
                    await cdp.send(
                        "Fetch.failRequest",
                        {**request_id, "errorReason": "BlockedByClient"},
                    )
                else:
                    await cdp.send("Fetch.continueResponse", request_id)
            except BrowserError:
                # A deadline or page close can invalidate a paused request.
                return

        try:
            cdp = await self.context.new_cdp_session(page)
            cdp.on("Fetch.requestPaused", check_redirect)
            # Playwright route callbacks only see the first request of an HTTP redirect chain.
            await cdp.send(
                "Fetch.enable",
                {
                    "patterns": [
                        {"resourceType": "Document", "requestStage": "Response"}
                    ]
                },
            )
            try:
                with _measure(self.component_seconds, "navigation"):
                    response = await page.goto(
                        url, wait_until="domcontentloaded", timeout=self.timeout_ms
                    )
            except BrowserError:
                if failure is not None:
                    raise failure from None
                raise
            if response is None:
                raise PageFailure("browser", "Navigation produced no HTTP response")
            source = normalize_url(response.url)
            if not first_party(source, self.domain):
                raise PageFailure(
                    "blocked_redirect",
                    "Navigation finished outside the first-party domain",
                )
            if not response.ok:
                raise PageFailure(
                    "http",
                    f"HTTP {response.status}",
                    status=response.status,
                    retryable=response.status in _TRANSIENT_HTTP
                    and not response.headers.get("retry-after"),
                )
            if response.headers.get("cf-mitigated", "").casefold() == "challenge":
                raise PageFailure(
                    "challenge",
                    "The site presented an access challenge",
                    status=response.status,
                )
            if "html" not in response.headers.get("content-type", "").lower():
                raise PageFailure(
                    "content_type",
                    "Response did not contain an HTML document",
                    status=response.status,
                )
            try:
                # Wait briefly for client-rendered content without waiting for analytics or long polls.
                with _measure(self.component_seconds, "dom_readiness"):
                    await page.wait_for_function(
                        "() => document.readyState === 'complete' && (document.body?.innerText.trim().length ?? 0) >= 80",
                        timeout=min(1800, self.timeout_ms),
                    )
            except BrowserTimeout:
                pass
            with _measure(self.component_seconds, "dom_extraction"):
                rendered = await self._capture_dom(cdp, url, source, response.status)
            if sum(len(block.text) for block in rendered.evidence) < 120:
                try:
                    with _measure(self.component_seconds, "dom_readiness"):
                        await page.wait_for_function(
                            """() => {
                                const main = document.querySelector('main, [role="main"]');
                                return main &&
                                    !main.querySelector('[aria-busy="true"], [data-loading="true"]') &&
                                    !main.matches('[aria-busy="true"], [data-loading="true"]') &&
                                    main.innerText.trim().length >= 140;
                            }""",
                            timeout=min(700, self.timeout_ms),
                        )
                except BrowserTimeout:
                    pass
                else:
                    with _measure(self.component_seconds, "dom_extraction"):
                        refreshed = await self._capture_dom(
                            cdp, url, source, response.status
                        )
                    if sum(len(block.text) for block in refreshed.evidence) > sum(
                        len(block.text) for block in rendered.evidence
                    ):
                        rendered = refreshed
            if not rendered.evidence and not rendered.discovered_links:
                raise PageFailure(
                    "empty_content",
                    "No usable rendered content",
                    status=response.status,
                )
            return rendered
        finally:
            self.page, self.expected = None, ""
            await page.close()

    async def _capture_dom(
        self, cdp, requested: str, source: str, status: int
    ) -> PageSnapshot:
        frame_tree = await cdp.send("Page.getFrameTree")
        world = await cdp.send(
            "Page.createIsolatedWorld",
            {
                "frameId": frame_tree["frameTree"]["frame"]["id"],
                "worldName": "lead-evidence",
            },
        )
        captured = await cdp.send(
            "Runtime.evaluate",
            {
                "contextId": world["executionContextId"],
                "returnByValue": True,
                "expression": f"({{url: location.href, title: document.title, dom: ({_extractor()})({str(self.profile_metadata).lower()})}})",
                "timeout": self.timeout_ms,
            },
        )
        if "exceptionDetails" in captured:
            raise PageFailure(
                "render", "Could not read rendered evidence from the main document"
            )
        snapshot = captured["result"]["value"]
        if normalize_url(snapshot["url"]) != source:
            raise PageFailure(
                "blocked_redirect", "The page changed URL while collecting evidence"
            )
        return snapshot_from_dom(
            snapshot["dom"], requested, source, snapshot["title"], status, self.domain
        )


async def _collect(
    site: RenderedSite, home: str, result: DomainResult, settings: CrawlSettings
) -> None:
    links: dict[str, DiscoveredLink] = {}
    known = page_history(result)
    fingerprints = {page_fingerprint(page) for page in result.pages} - {None}
    seen, covered = set(), set()
    url, reason, category = home, "homepage", ""
    while len(seen) < settings.max_pages:
        site.prior_pages = known.copy()
        key = page_key(url)
        seen.add(key)
        known.add(key)
        for number in (1, 2):
            attempt = PageAttempt(url=url, reason=reason, attempt=number)
            result.attempts.append(attempt)
            try:
                page = await site.read(url)
            except PageFailure as exc:
                attempt.outcome = "failed"
                result.errors.append(
                    CrawlFailure(
                        url=url,
                        kind=exc.kind,
                        message=str(exc),
                        status_code=exc.status,
                        retryable=exc.retryable,
                    )
                )
                if exc.retryable and number == 1:
                    continue
            else:
                attempt.outcome = "success"
                known.add(page_key(page.source_url))
                signature = page_fingerprint(page)
                if signature and signature in fingerprints:
                    result.duplicate_content_retrievals += 1
                    break
                fingerprints.add(signature)
                result.pages.append(page)
                if category:
                    covered.add(category)
                for link in page.discovered_links:
                    current = links.get(link.url)
                    if current is None:
                        links[link.url] = link
                        result.discovered_links.append(link)
                    elif _candidate(link)[0] > _candidate(current)[0]:
                        links[link.url] = link
            break
        if len(seen) == settings.max_pages:
            result.stop_reason = "page_limit"
            break
        final_slot = len(seen) == settings.max_pages - 1
        if result.duplicate_candidates is not None:
            result.duplicate_candidates.update(
                link.url
                for link in links.values()
                if link.kind == "first_party"
                and page_key(link.url) in known
                and link.url not in {attempt.url for attempt in result.attempts}
            )
        candidates = rank_links(links.values(), known, covered, final_slot=final_slot)
        routes = known | {page_key(link.url) for link in candidates}
        result.navigation_decisions.append(
            navigation_decision(
                [
                    (link.url, category, score)
                    for link in candidates
                    for score, category in [
                        _navigation_score(link, covered, routes, final_slot)
                    ]
                ],
                links.values(),
                known,
            )
        )
        if not candidates:
            break
        selected = candidates[0]
        _, category = _candidate(selected)
        prefix = (
            "targeted discovery"
            if final_slot and category not in covered
            else "rendered link"
        )
        url, reason = selected.url, f"{prefix} ({category}) from {selected.source_url}"


async def launch_browser(playwright, *, headed=False):
    return await playwright.chromium.launch(
        headless=not headed,
        chromium_sandbox=True,
        args=[
            "--disable-quic",
            "--disable-http2",
            "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
        ],
    )


@asynccontextmanager
async def open_rendered_site(browser, company: str, timeout_ms: int):
    proxy = FirstPartyProxy(company)
    async with proxy as options:
        context = await browser.new_context(
            proxy=options, service_workers="block", accept_downloads=False
        )
        try:
            site = RenderedSite(context, proxy, timeout_ms)
            await site.prepare()
            yield site
        finally:
            async with asyncio.timeout(5):
                await context.close()


def company_origin(domain: str) -> str:
    home = normalize_url(domain if "://" in domain else f"https://{domain}")
    parts = urlsplit(home)
    if parts.path != "/" or parts.query or "?" in domain or "#" in domain:
        raise UnsafeDestination("Expected a company hostname or an origin URL")
    return home


async def crawl_domain(
    browser,
    domain: str,
    settings: CrawlSettings,
    *,
    site_factory=None,
    deadline: float | None = None,
) -> DomainResult:
    start = monotonic()
    result = DomainResult(domain=domain)
    try:
        home = company_origin(domain)
    except (UnicodeError, ValueError):
        result.stop_reason = "invalid_domain"
        result.errors.append(
            CrawlFailure(
                kind="invalid_domain", message="Expected a public company origin"
            )
        )
    else:
        company = registered_domain(urlsplit(home).hostname)
        deadline = (
            min(deadline, start + settings.deadline_seconds)
            if deadline is not None
            else start + settings.deadline_seconds
        )
        try:
            async with asyncio.timeout(max(0, deadline - monotonic())):
                site_context = (
                    site_factory(company, settings.timeout_ms)
                    if site_factory
                    else open_rendered_site(browser, company, settings.timeout_ms)
                )
                async with site_context as site:
                    result.component_seconds = getattr(site, "component_seconds", None)
                    result.duplicate_candidates = getattr(
                        site, "duplicate_candidates", None
                    )
                    await _collect(site, home, result, settings)
        except TimeoutError:
            result.stop_reason = "deadline"
            active = (
                result.attempts[-1]
                if result.attempts and result.attempts[-1].outcome == "started"
                else None
            )
            if active is not None:
                active.outcome = "failed"
            result.errors.append(
                CrawlFailure(
                    url=active.url if active else None,
                    kind="deadline",
                    message="Domain deadline expired during collection or cleanup",
                )
            )
        except (BrowserError, OSError) as exc:
            result.stop_reason = "setup_error"
            active = (
                result.attempts[-1]
                if result.attempts and result.attempts[-1].outcome == "started"
                else None
            )
            if active is not None:
                active.outcome = "failed"
            message = (
                str(exc)
                if isinstance(exc, OSError)
                else "Browser context setup or cleanup failed"
            )
            result.errors.append(
                CrawlFailure(
                    url=active.url if active else None, kind="setup", message=message
                )
            )
    if result.pages:
        failures = {
            attempt.url for attempt in result.attempts if attempt.outcome == "failed"
        }
        successes = {
            attempt.url for attempt in result.attempts if attempt.outcome == "success"
        }
        result.status = (
            "partial"
            if failures - successes or result.stop_reason in {"deadline", "setup_error"}
            else "complete"
        )
    result.duration_seconds = round(monotonic() - start, 3)
    return result


async def crawl_domains(
    domains: list[str], settings: CrawlSettings, *, headed: bool = False
) -> list[DomainResult]:
    start = monotonic()
    results = []
    try:
        async with async_playwright() as playwright:
            browser = await launch_browser(playwright, headed=headed)
            try:
                for domain in domains:
                    results.append(await crawl_domain(browser, domain, settings))
            finally:
                await browser.close()
    except (BrowserError, OSError) as exc:
        message = (
            "Chromium executable is missing. Run `uv run playwright install chromium`."
            if "Executable doesn't exist" in str(exc)
            else "Chromium startup or shutdown failed"
        )
        if results and len(results) == len(domains):
            if results[-1].status == "complete":
                results[-1].status = "partial"
            results[-1].errors.append(
                CrawlFailure(kind="browser_cleanup", message=message)
            )
        results.extend(
            DomainResult(
                domain=domain,
                stop_reason="browser_error",
                duration_seconds=round(monotonic() - start, 3),
                errors=[CrawlFailure(kind="browser", message=message)],
            )
            for domain in domains[len(results) :]
        )
    return results

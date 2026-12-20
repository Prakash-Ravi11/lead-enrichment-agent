import asyncio
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from playwright.sync_api import sync_playwright

import browse
import navigation
from browse import (
    CrawlSettings,
    DiscoveredLink,
    DomainResult,
    PageFailure,
    PageSnapshot,
    _collect,
    crawl_domains,
    rank_links,
    robots_allows,
    snapshot_from_dom,
)
from main import main, write_results
from navigation import (
    UnsafeDestination,
    connect_public,
    first_party,
    normalize_url,
    redirect_target,
)

FIXTURE = Path(__file__).parent / "fixtures" / "attribution.html"
SOURCE = "https://example.com/"


def test_url_normalization_preserves_query_order_and_encoding():
    canonical = normalize_url(
        "HTTPS://Example.COM.:443/a?utm_source=x&v=a%20b&v=second&flag#bio"
    )
    assert canonical == "https://example.com/a?v=a%20b&v=second&flag"
    assert (
        normalize_url(
            "../a?v=a%20b&v=second&flag&FBCLID=x", "https://example.com/team/"
        )
        == canonical
    )
    assert normalize_url("https://example.com:443") == SOURCE


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/",
        "http://127.0.0.1/",
        "http://[::1]/",
        "http://2130706433/",
        "http://0x7f000001/",
        "http://example.com:8080/",
        "https://example.com:",
        "https://example.com@other.com/",
        "https://example.com\\@other.com/",
        "https:///example.com",
        "https://example.com/%AB%C",
        "file:///tmp/file",
        "javascript:alert(1)",
    ],
)
def test_unsafe_url_is_not_crawlable(url):
    assert not first_party(url, "example.com")


def test_domain_boundary_uses_bundled_public_and_private_suffixes():
    assert first_party("https://api.docs.example.co.uk/contact", "example.co.uk")
    assert not first_party("https://example.co.uk.unrelated.com/", "example.co.uk")
    assert not first_party("https://notexample.co.uk/", "example.co.uk")
    assert first_party("https://docs.acme.github.io/", "acme.github.io")
    assert not first_party("https://another.github.io/", "acme.github.io")


def test_redirect_validation_preserves_redirect_semantics():
    assert redirect_target(
        SOURCE, "//docs.example.com/team?utm_source=required", "example.com"
    ) == ("https://docs.example.com/team?utm_source=required")
    for value in (
        "//unrelated.com/",
        "//127.0.0.1/a",
        "https://example.com:80/",
        "data:text/html,Hi",
    ):
        with pytest.raises(UnsafeDestination):
            redirect_target(SOURCE, value, "example.com")


def test_dns_mixed_answers_are_rejected_before_connecting(monkeypatch):
    async def check():
        loop = asyncio.get_running_loop()
        answers = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443))
            for ip in ("93.184.216.34", "192.168.1.2")
        ]
        monkeypatch.setattr(loop, "getaddrinfo", AsyncMock(return_value=answers))
        dial = AsyncMock()
        monkeypatch.setattr(loop, "sock_connect", dial)
        with pytest.raises(UnsafeDestination, match="non-public"):
            await connect_public("docs.example.com", 443, "example.com")
        dial.assert_not_called()

    asyncio.run(check())


def test_dns_validated_socket_address_is_reused(monkeypatch):
    async def check():
        loop = asyncio.get_running_loop()
        address = ("93.184.216.34", 443)
        lookup = AsyncMock(
            return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", address)]
        )
        dial = AsyncMock(side_effect=OSError)
        monkeypatch.setattr(loop, "getaddrinfo", lookup)
        monkeypatch.setattr(loop, "sock_connect", dial)
        with pytest.raises(OSError, match="validated public address"):
            await connect_public("docs.example.com", 443, "example.com")
        lookup.assert_awaited_once()
        assert dial.await_args.args[1] is address
        assert dial.await_args.args[0].fileno() == -1

    asyncio.run(check())


def link(path: str, text: str = "", *, kind="first_party") -> DiscoveredLink:
    return DiscoveredLink(
        url=SOURCE + path, text=text, source_url=SOURCE, kind=kind, in_navigation=True
    )


def test_ranking_is_deterministic_and_uses_coverage():
    about = link("company")
    support = link("support")
    docs = link("docs")
    team = link("team")
    legal = link("privacy", "About")
    expected = [about, team, support, docs]
    assert rank_links([docs, team, legal, support, about], set(), set()) == expected
    assert rank_links(list(reversed(expected)), set(), set()) == expected
    assert (
        rank_links(expected, {about.url}, {"company", "team"}, final_slot=True)[0]
        == support
    )


def test_ranking_distinguishes_team_pages_from_unrelated_link_text():
    contact = link("company/contact-us")
    team = link("company/leadership")
    docs = link("chat/session-management", "Session management for teams")
    customer = link("customer-stories/app", "How a team shipped a new app")
    careers = link("company/careers", "Join the team")
    assert rank_links(
        [contact, team, docs, customer, careers],
        set(),
        {"company", "contact"},
        final_slot=True,
    ) == [team, customer, contact]


def test_product_description_ranks_ahead_of_customer_index():
    platform = link("platform", "Platform")
    customers = link("customers", "Customers")
    assert rank_links([customers, platform], set(), {"contact"}, final_slot=True) == [
        platform,
        customers,
    ]


@pytest.fixture(scope="module")
def rendered_snapshot():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(chromium_sandbox=True)
        try:
            context = browser.new_context(offline=True)
            page = context.new_page()
            page.set_content(
                FIXTURE.read_text(encoding="utf-8").replace(
                    "<head>", f'<head><base href="{SOURCE}">'
                )
            )
            raw = page.evaluate(browse._extractor())
            return (
                snapshot_from_dom(
                    raw, SOURCE, SOURCE, page.title(), 200, "example.com"
                ),
                raw,
            )
        finally:
            browser.close()


def test_fixture_preserves_investor_employee_and_customer_context(rendered_snapshot):
    snapshot, _ = rendered_snapshot
    investor = next(
        block for block in snapshot.evidence if block.section_heading == "Avery Lin"
    )
    employee = next(
        block for block in snapshot.evidence if block.section_heading == "River Gray"
    )
    customer = next(block for block in snapshot.evidence if "Casey Jones" in block.text)
    assert investor.heading_hierarchy == ["Orbit Relay", "Investors", "Avery Lin"]
    assert investor.text == "Founder of Lantern Labs Avery's profile"
    assert employee.heading_hierarchy == ["Orbit Relay", "Leadership", "River Gray"]
    assert employee.text == "Chief Technology Officer at Orbit Relay"
    assert customer.heading_hierarchy == ["Orbit Relay", "Customer testimonials"]
    assert "removed a manual step" in customer.text and "Ridge Travel" in customer.text
    assert "Taylor" not in customer.text
    assert {investor.context_kind, employee.context_kind, customer.context_kind} == {
        "card"
    }
    assert (
        len([block for block in snapshot.evidence if "Lantern Labs" in block.text]) == 1
    )
    assert all(
        "Secret Person" not in block.text and "Display None" not in block.text
        for block in snapshot.evidence
    )


def test_discovery_deduplicates_and_preserves_contact_links(rendered_snapshot):
    snapshot, _ = rendered_snapshot
    assert [item.url for item in snapshot.discovered_links].count(
        SOURCE + "company"
    ) == 1
    assert any(
        item.url == SOURCE + "support?product=relay"
        for item in snapshot.discovered_links
    )
    assert any(
        item.kind == "mailto" and item.in_navigation
        for item in snapshot.discovered_links
    )
    assert (
        len([item for item in snapshot.discovered_links if item.kind == "linkedin"])
        == 2
    )
    assert any(
        block.links and block.links[0].kind == "mailto" for block in snapshot.evidence
    )


def test_unlabeled_grid_cards_and_quotes_keep_local_attribution(rendered_snapshot):
    snapshot, _ = rendered_snapshot
    investors = [
        block
        for block in snapshot.evidence
        if block.section_heading == "Individual investors"
    ]
    assert {
        (block.context_kind, block.context_label, block.text) for block in investors
    } == {
        ("card", "Drew Foster", "Drew Foster Founder, Stellar Works"),
        ("card", "Jess Vale", "Jess Vale Partner, Bay Fund"),
    }
    quote = next(block for block in snapshot.evidence if "Lee Santos" in block.text)
    assert quote.context_kind == "card" and "the first week" in quote.text
    assert "Taylor Chen" not in quote.text
    assert [item.url for item in quote.links] == [SOURCE + "customers/blue-rail"]
    north = next(
        block for block in snapshot.evidence if block.section_heading == "North Lake"
    )
    assert [item.url for item in north.links] == [SOURCE + "customers/north-lake"]


def test_evidence_ids_are_deterministic_and_scope_sensitive(rendered_snapshot):
    snapshot, raw = rendered_snapshot
    second = snapshot_from_dom(raw, SOURCE, SOURCE, snapshot.title, 200, "example.com")
    elsewhere = snapshot_from_dom(
        raw, SOURCE + "other", SOURCE + "other", snapshot.title, 200, "example.com"
    )
    assert [block.id for block in snapshot.evidence] == [
        block.id for block in second.evidence
    ]
    assert not (
        {block.id for block in snapshot.evidence}
        & {block.id for block in elsewhere.evidence}
    )


def test_robots_honors_specific_groups_wildcards_and_largest_match():
    rules = "User-agent: *\nDisallow: /all\nUser-agent: LeadEnrichmentAgent\nDisallow: /team*\nAllow: /team/open$\n"
    assert robots_allows(rules, SOURCE + "all")
    assert not robots_allows(rules, SOURCE + "%74eam/internal")
    assert robots_allows(rules, SOURCE + "team/open")
    assert not robots_allows(rules, SOURCE + "team/open?draft=1")


def test_retry_and_targeted_page_budget():
    urls = ["company", "team", "support", "product", "docs", "pricing", "solutions"]
    attempted = []

    async def read(url):
        attempted.append(url)
        if len(attempted) == 1:
            raise PageFailure("timeout", "Transient timeout", retryable=True)
        found = [link(path) for path in urls] if url == SOURCE else []
        return PageSnapshot(
            requested_url=url,
            source_url=url,
            title="Fixture",
            status_code=200,
            evidence=[],
            discovered_links=found,
        )

    result = DomainResult(domain="example.com")
    asyncio.run(_collect(SimpleNamespace(read=read), SOURCE, result, CrawlSettings()))
    assert attempted[:2] == [SOURCE, SOURCE]
    assert (
        len(attempted) == 7 and result.pages_attempted == result.pages_successful == 6
    )
    assert result.stop_reason == "page_limit"
    assert "targeted discovery" in result.attempts[-1].reason
    assert result.errors[0].kind == "timeout"


def test_duplicate_counter_ignores_contact_and_external_links():
    home = link("")
    contact = link("company")
    email = DiscoveredLink(
        url="mailto:hello@example.com",
        text="Email",
        kind="mailto",
        source_url=SOURCE,
        in_navigation=True,
    )
    linkedin = DiscoveredLink(
        url="https://linkedin.com/in/rivergray/",
        text="LinkedIn",
        kind="linkedin",
        source_url=SOURCE,
        in_navigation=True,
    )

    async def read(url):
        return PageSnapshot(
            requested_url=url,
            source_url=url,
            title="Example",
            status_code=200,
            evidence=[],
            discovered_links=[home, contact, email, linkedin] if url == SOURCE else [],
        )

    result = DomainResult(domain="example.com", duplicate_candidates=set())
    asyncio.run(
        _collect(SimpleNamespace(read=read), SOURCE, result, CrawlSettings(max_pages=2))
    )
    assert result.pages_attempted == 2 and result.pages_successful == 2


def test_live_browser_flow_uses_only_mocked_egress(monkeypatch):
    async def check():
        html = FIXTURE.read_text(encoding="utf-8").encode()
        requests = []

        async def serve(reader, writer):
            try:
                raw = await reader.readuntil(b"\r\n\r\n")
                lines = raw.decode().split("\r\n")
                path = lines[0].split()[1]
                host = next(
                    line.split(": ", 1)[1]
                    for line in lines
                    if line.lower().startswith("host: ")
                )
                requests.append((host, path))
                status, body, extra = "200 OK", html, ""
                kind = "text/html"
                if path == "/robots.txt":
                    kind, body = "text/plain", b"User-agent: *\nDisallow: /pricing\n"
                elif host == "blocked.example.com":
                    status, body, extra = (
                        "302 Found",
                        b"",
                        "Location: http://outside.example.org/\r\n",
                    )
                elif host == "slow.example.com":
                    await asyncio.sleep(1)
                elif host == "robots.example.com":
                    status, body, extra = "302 Found", b"", "Location: /pricing\r\n"
                elif host == "missing.example.com":
                    status, body = "404 Not Found", b"missing"
                elif host == "forbidden.example.com":
                    status, body = "403 Forbidden", b"forbidden"
                elif host == "limited.example.com":
                    status, body, extra = (
                        "429 Too Many Requests",
                        b"wait",
                        "Retry-After: 2\r\n",
                    )
                elif (
                    host == "upstream.example.com" and requests.count((host, path)) == 1
                ):
                    status, body = "500 Internal Server Error", b"temporary"
                elif host == "challenge.example.com":
                    body = (
                        b"<title>Just a moment...</title><h1>Verify you are human</h1>"
                    )
                elif host == "empty.example.com":
                    body = b"<html><body></body></html>"
                elif host == "delayed.example.com":
                    body = b"""<main id="copy"></main><script>
                    setTimeout(() => document.querySelector('#copy').textContent = 'Example routes customer calls to support teams. Its voice platform helps businesses deploy automated service for phone calls.', 200);
                    </script>"""
                elif host == "loop.example.com":
                    target = "/" if path == "/loop" else "/loop"
                    status, body, extra = "302 Found", b"", f"Location: {target}\r\n"
                elif path == "/" and host == "example.com":
                    status, body, extra = (
                        "302 Found",
                        b"",
                        "Location: http://docs.example.com/company\r\n",
                    )
                writer.write(
                    f"HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {len(body)}\r\n"
                    f"{extra}Connection: close\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
            except (OSError, asyncio.IncompleteReadError):
                pass
            finally:
                writer.close()

        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]

            async def mock_connect(host, port_requested, domain):
                if not first_party(f"http://{host}/", domain) or port_requested != 80:
                    raise UnsafeDestination("Destination blocked by fixture boundary")
                if host == "dns.example.com":
                    raise socket.gaierror("Fixture DNS failure")
                connection = socket.socket()
                connection.setblocking(False)
                await asyncio.get_running_loop().sock_connect(
                    connection, ("127.0.0.1", port)
                )
                return connection

            monkeypatch.setattr(navigation, "connect_public", mock_connect)
            monkeypatch.setattr(navigation, "getproxies", lambda: {})
            results = await crawl_domains(
                [
                    "http://blocked.example.com",
                    "http://missing.example.com",
                    "http://robots.example.com",
                    "http://example.com",
                ],
                CrawlSettings(max_pages=1, timeout_ms=4000, deadline_seconds=8),
            )
            assert results[0].errors[0].kind == "blocked_redirect", results[0]
            assert results[1].errors[0].status_code == 404
            assert results[2].errors[0].kind == "robots"
            assert ("robots.example.com", "/pricing") not in requests
            assert results[3].pages[0].source_url == "http://docs.example.com/company"
            assert results[3].evidence_blocks > 0
            assert not any(host == "outside.example.org" for host, _ in requests)
            [timed] = await crawl_domains(
                ["http://slow.example.com"],
                CrawlSettings(max_pages=1, timeout_ms=250, deadline_seconds=5),
            )
            assert [error.kind for error in timed.errors] == ["timeout", "timeout"], (
                timed
            )
            assert timed.pages_attempted == 1 and len(timed.attempts) == 2
            browser_cases = [
                "forbidden",
                "limited",
                "upstream",
                "challenge",
                "empty",
                "delayed",
                "loop",
                "dns",
            ]
            (
                forbidden,
                limited,
                upstream,
                challenge,
                empty,
                delayed,
                loop,
                dns,
            ) = await crawl_domains(
                [f"http://{name}.example.com" for name in browser_cases],
                CrawlSettings(max_pages=1, timeout_ms=4000, deadline_seconds=8),
            )
            assert (
                forbidden.errors[0].status_code == 403 and len(forbidden.attempts) == 1
            )
            assert limited.errors[0].status_code == 429 and len(limited.attempts) == 1
            assert (
                upstream.errors[0].status_code == 500 and upstream.pages_successful == 1
            )
            assert len(upstream.attempts) == 2
            assert not challenge.pages and challenge.errors[0].kind == "challenge"
            assert not empty.pages and empty.errors[0].kind == "empty_content"
            assert any(
                "Example routes customer calls" in evidence.text
                for evidence in delayed.pages[0].evidence
            )
            assert not loop.pages and loop.errors[0].kind == "blocked_redirect"
            assert not dns.pages and dns.errors[0].kind == "browser"

    asyncio.run(check())


def test_deadline_stops_pending_work_and_closes_context(monkeypatch):
    context = SimpleNamespace(close=AsyncMock())
    browser = SimpleNamespace(new_context=AsyncMock(return_value=context))
    monkeypatch.setattr(navigation, "getproxies", lambda: {})
    monkeypatch.setattr(browse.RenderedSite, "__init__", lambda *args: None)
    monkeypatch.setattr(browse.RenderedSite, "prepare", AsyncMock())

    async def slow(*_args):
        await asyncio.sleep(10)

    monkeypatch.setattr(browse.RenderedSite, "read", slow)
    result = asyncio.run(
        browse.crawl_domain(browser, "example.com", CrawlSettings(deadline_seconds=0.1))
    )
    assert result.stop_reason == "deadline" and result.pages_attempted == 1
    assert result.duration_seconds < 1
    assert result.attempts[0].outcome == "failed"
    context.close.assert_awaited_once()


def test_batch_closes_browser_and_keeps_results_after_context_failure(monkeypatch):
    browser = SimpleNamespace(
        new_context=AsyncMock(
            side_effect=browse.BrowserError("context creation failed")
        ),
        close=AsyncMock(),
    )
    driver = SimpleNamespace(
        chromium=SimpleNamespace(launch=AsyncMock(return_value=browser))
    )

    class PlaywrightSession:
        async def __aenter__(self):
            return driver

        async def __aexit__(self, *_exc):
            pass

    monkeypatch.setattr(browse, "async_playwright", PlaywrightSession)
    monkeypatch.setattr(navigation, "getproxies", lambda: {})
    results = asyncio.run(
        crawl_domains(["example.com", "localhost", "example.org"], CrawlSettings())
    )
    assert [result.stop_reason for result in results] == [
        "setup_error",
        "invalid_domain",
        "setup_error",
    ]
    assert browser.new_context.await_count == 2
    browser.close.assert_awaited_once()


def test_json_and_cli_preserve_failed_domains(tmp_path, rendered_snapshot, monkeypatch):
    snapshot, _ = rendered_snapshot
    path = tmp_path / "nested" / "crawl.json"
    result = DomainResult(domain="example.com", status="complete", pages=[snapshot])
    write_results(path, [result])
    import json

    assert json.loads(path.read_text(encoding="utf-8"))["domains"][0][
        "evidence_blocks"
    ] == len(snapshot.evidence)
    run = AsyncMock(
        return_value=[
            result,
            DomainResult(domain="invalid", stop_reason="invalid_domain"),
        ]
    )
    monkeypatch.setattr("main.crawl_domains", run)
    assert (
        main(
            [
                "--domains",
                "example.com",
                "invalid",
                "--crawl-only",
                "--max-pages",
                "2",
                "--output",
                str(path),
            ]
        )
        == 1
    )
    assert run.await_args.args[1].max_pages == 2
    assert [
        domain["domain"]
        for domain in json.loads(path.read_text(encoding="utf-8"))["domains"]
    ] == ["example.com", "invalid"]

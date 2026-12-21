import asyncio
import json
from unittest.mock import Mock

import pytest
from test_browse import link as nav_link
from test_verify import BASE, block, link, page
from test_verify import saved as saved

import groq_provider
import main
from benchmark import elapsed_metrics
from browse import (
    PageSnapshot,
    _extractor,
    page_fingerprint,
    page_key,
    rank_links,
    snapshot_from_dom,
)
from extract import ExtractionSettings, SupportedTextClaim
from groq_provider import FreePlanBudget
from navigation import normalize_url
from recovery import RecoverySettings, rank_discovery, recover_domain
from verify import verify_domain


def replay(saved):
    record, crawl, _ = saved
    baseline = verify_domain(record, crawl)
    result, _ = asyncio.run(
        recover_domain(
            baseline,
            record,
            crawl,
            RecoverySettings(max_pages=0, max_requests=0),
            ExtractionSettings(),
            dry_run=True,
        )
    )
    return result


@pytest.mark.parametrize(
    "audience",
    [
        "independent surveyors and pilot crews",
        "families with young children",
        "regional museum conservators",
    ],
)
def test_saved_audience_uses_explicit_intent_in_different_industries(saved, audience):
    record, crawl, _ = saved
    record.target_audience = None
    record.evidence = []
    crawl.pages[0].evidence[2].text = f"Our service is designed for {audience}."
    assert replay(saved).target_audience.text == audience[0].upper() + audience[1:]


def test_recovers_the_actual_audience_instead_of_software_objects_or_own_staff(saved):
    record, crawl, _ = saved
    record.target_audience = None
    record.evidence = []
    page_snapshot = crawl.pages[0]
    page_snapshot.evidence[2].text = "One platform for your apps, agents and workflow."
    page_snapshot.evidence.extend(
        [
            block(
                "internal",
                "We are designers and researchers.",
                headings=[
                    "Building tools for the next era of design",
                    "Meet the people behind Example",
                ],
            ),
            block(
                "objective",
                "Protect the services you deploy.",
                headings=["Built for safe AI adoption"],
            ),
            block(
                "market",
                "Example offers research tools designed for cultural institutions of all sizes.",
            ),
        ]
    )
    assert replay(saved).target_audience.text == "Cultural institutions of all sizes"


@pytest.mark.parametrize(
    "adoption",
    [
        "More than 2 million customers use Example.",
        "Used by more than 2 million users.",
        "Trusted by 2,000+ customers.",
    ],
)
def test_cited_adoption_count_does_not_fill_intended_audience(saved, adoption):
    record, crawl, ids = saved
    record.evidence = []
    crawl.pages[0].evidence[
        2
    ].text = f"{adoption} The service is designed for independent surveyors."
    record.target_audience = SupportedTextClaim(
        text=adoption,
        evidence_ids=[ids["audience"]],
    )
    assert verify_domain(record, crawl).target_audience is None
    assert replay(saved).target_audience.text == "Independent surveyors"


def test_recovery_ignores_possessed_product_objects_and_setup_controls(saved):
    record, crawl, _ = saved
    record.evidence = []
    source = crawl.pages[0].evidence[2]
    source.text = (
        "One platform for all your chat agents. "
        "Built for developers, ready for business. "
        "Tools for your team (or Add from the menu)."
    )
    record.target_audience = None
    assert replay(saved).target_audience.text == "Developers"


@pytest.mark.parametrize(
    "heading", ["Our people", "Who leads Example", "Meet the people behind Example"]
)
def test_named_team_card_and_neighboring_customer_preserve_profile_scope(
    saved, heading
):
    record, crawl, _ = saved
    record.leadership = []
    path = "/about/organization"
    home = BASE + path
    people = [
        block(
            "leader",
            "Dana Hart Chief Executive Officer",
            path=path,
            headings=[heading],
            label="Dana Hart",
            links=[
                link(home, "https://linkedin.com/in/danahart/", "LinkedIn", "linkedin")
            ],
        ),
        block(
            "operating",
            "Alex Wynn COO",
            path=path,
            headings=[heading],
            label="Alex Wynn",
        ),
        block(
            "funding",
            "Taylor Pike Chief Executive Officer",
            path=path,
            headings=[heading, "Investors"],
            label="Taylor Pike",
        ),
        block(
            "quote",
            "Quinn Cole Chief Executive Officer",
            path=path,
            headings=[heading, "Testimonials"],
            label="Quinn Cole",
        ),
        block(
            "past",
            "Frances Lane Former CEO",
            path=path,
            headings=[heading],
            label="Frances Lane",
        ),
        block(
            "external",
            "Cameron Hill CTO at Another Organization",
            path=path,
            headings=[heading],
            label="Cameron Hill",
        ),
    ]
    crawl.pages[1] = page(path, people)
    result = replay(saved)
    assert {person.name for person in result.leadership} == {"Dana Hart", "Alex Wynn"}
    assert (
        next(
            person.linkedin_url
            for person in result.leadership
            if person.name == "Dana Hart"
        )
        == "https://linkedin.com/in/danahart/"
    )


def test_rendered_adjacent_profile_links_belong_to_their_own_team_card(saved):
    from playwright.sync_api import sync_playwright

    record, crawl, _ = saved
    record.leadership = []
    source = BASE + "/company/about"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(chromium_sandbox=True)
        try:
            context = browser.new_context(offline=True)
            tab = context.new_page()
            tab.set_content("""<main><h1>Who leads Example</h1>
                <div><h2>Dana Hart</h2><p>CEO</p><a href="https://linkedin.com/in/danahart/">LinkedIn</a></div>
                <div><h2>Alex Wynn</h2><p>COO</p><a href="https://linkedin.com/in/alexwynn/">LinkedIn</a></div>
                <section><h2>Testimonials</h2><figure><blockquote>We appreciated the tool.</blockquote><figcaption>Quinn Cole, CEO at Another Organization</figcaption></figure></section>
                </main>""")
            snapshot = snapshot_from_dom(
                tab.evaluate(_extractor()),
                source,
                source,
                "Example",
                200,
                "example.com",
            )
        finally:
            browser.close()
    crawl.pages[1] = snapshot
    result = replay(saved)
    assert {person.name: person.linkedin_url for person in result.leadership} == {
        "Dana Hart": "https://linkedin.com/in/danahart/",
        "Alex Wynn": "https://linkedin.com/in/alexwynn/",
    }


def test_adjacent_social_row_preserves_named_biography_heading():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(chromium_sandbox=True)
        try:
            tab = browser.new_context(offline=True).new_page()
            tab.set_content("""<main><section><div><h2>Dana Hart</h2><p>Chief Executive Officer</p></div>
                <div><a href="https://linkedin.com/in/danahart/">Connect with Dana on LinkedIn</a></div>
                </section></main>""")
            raw = tab.evaluate(_extractor())
        finally:
            browser.close()
    linked = next(
        block
        for block in raw["blocks"]
        if any("/in/danahart/" in link["url"] for link in block["links"])
    )
    assert linked["headings"][-1] == "Dana Hart"


@pytest.mark.parametrize(
    ("source", "claim", "expected"),
    [
        (
            "Autonomous teams test and ship software at machine speed. Example provides test workflow tools.",
            "Example lets teams test and ship software at machine speed.",
            False,
        ),
        (
            "Example aims to eliminate duplicate manual data entry across referrals.",
            "Example eliminates duplicate manual data entry across referrals.",
            False,
        ),
        (
            "Example reduces handoffs for billing teams by routing requests to the right queue.",
            "Example reduces handoffs for billing teams by routing requests to the right queue.",
            True,
        ),
        (
            "Example helps teams design reporting dashboards. Its tools give agents reporting context.",
            "Example helps agents design reporting dashboards.",
            False,
        ),
        (
            "Every project is a full hosted database, the world's most trusted database.",
            "Every project is a full hosted database, the world's most trusted database.",
            "Every project is a full hosted database.",
        ),
    ],
)
def test_high_strength_claim_requires_same_product_relationship(
    saved, source, claim, expected
):
    record, crawl, ids = saved
    record.evidence = []
    crawl.pages[0].evidence[1].text = source
    record.overview.second = SupportedTextClaim(
        text=claim, evidence_ids=[ids["routing"]]
    )
    verified = verify_domain(record, crawl)
    assert verified.overview.first == record.overview.first
    if isinstance(expected, str):
        assert verified.overview.second.text == expected
    else:
        assert bool(verified.overview.second) is expected


def test_referral_variants_share_key_and_pagination_is_preserved():
    assert (
        page_key(
            "https://www.example.com/sales/?help_center_source=%2Fhelp&help_center_entrypoint=sidebar"
        )
        == "https://example.com/sales"
    )
    assert (
        normalize_url(
            "https://example.com/products?feed_source=%2Fretail&feed_entrypoint=nav&page=3&cursor=X"
        )
        == "https://example.com/products?page=3&cursor=X"
    )
    assert (
        normalize_url("https://example.com/data?feed_source=retail&page=3")
        == "https://example.com/data?feed_source=retail&page=3"
    )
    assert (
        normalize_url("https://example.com/data?feed_source=retail&feed_entrypoint=nav")
        == "https://example.com/data?feed_source=retail&feed_entrypoint=nav"
    )


def test_rank_favors_uncovered_product_over_duplicate_contact_kind():
    contact = nav_link("contact")
    product = nav_link("platform")
    assert rank_links([contact, product], set(), {"contact"})[0] == product


def test_recovery_can_follow_meaningful_pagination_when_leadership_is_missing(saved):
    _, crawl, _ = saved
    news = BASE + "/newsroom"
    next_page = news + "?page=2"
    crawl.discovered_links += [
        link(news, news, "Newsroom", "first_party"),
        link(news, next_page, "Next", "first_party"),
    ]
    assert (
        rank_discovery(crawl, ["leadership"], [], {page_key(news)})[0][0] == next_page
    )


def test_exact_duplicate_content_ignores_request_url_but_keeps_meaningful_changes():
    one = page(
        "/about", [block("a", "Distinct visible information about the company. " * 8)]
    )
    duplicate = one.model_copy(
        update={"requested_url": BASE + "/about?ref_src=sidebar"}
    )
    different = PageSnapshot.model_validate(one.model_dump())
    different.evidence[0].text += " This version describes a separate service."
    assert page_fingerprint(one) == page_fingerprint(duplicate)
    assert page_fingerprint(one) != page_fingerprint(different)


def test_clock_partitions_overlapping_retry_provider_and_local_delays(monkeypatch):
    t = [40.0]
    monkeypatch.setattr(groq_provider, "monotonic", lambda: t[0])
    monkeypatch.setattr(
        groq_provider, "sleep", lambda seconds: t.__setitem__(0, t[0] + seconds)
    )
    budget = FreePlanBudget(1000, 1)
    budget.reserve(100)
    budget.observe(
        {
            "retry-after": "10",
            "x-ratelimit-remaining-tokens": "0",
            "x-ratelimit-reset-tokens": "30s",
        },
        rate_limited=True,
    )
    budget.reserve(100)
    assert budget.wait_seconds == 60
    assert [
        budget.telemetry[key]
        for key in ("http_429_wait", "provider_limit_wait", "local_pacing")
    ] == [10, 20, 30]
    assert elapsed_metrics(80, 60) == {
        "elapsed_seconds": 80,
        "rate_wait_seconds": 60,
        "wait_percent": 75,
        "elapsed_excluding_wait_seconds": 20,
    }
    assert elapsed_metrics(80, None)["elapsed_excluding_wait_seconds"] is None


def test_summary_reads_saved_rows_without_loading_provider_or_dotenv(
    tmp_path, monkeypatch, capsys
):
    benchmark = tmp_path / "run-history"
    benchmark.mkdir()
    usage = dict(
        duration_seconds=10,
        rate_wait_seconds=2,
        api_requests=1,
        total_tokens=30,
        pages_attempted=2,
    )
    row = dict(
        domain="example.com",
        initial=dict(confidence_score=0.3),
        final=dict(confidence_score=0.5, usage=usage, rejected_candidates=1),
        recovery_usage=usage,
    )
    path = benchmark / "benchmark.json"
    path.write_text(json.dumps({"domains": [row]}), encoding="utf-8")
    before = path.read_bytes()
    monkeypatch.setattr(main, "BENCHMARK_ROOT", tmp_path)
    forbidden = Mock(side_effect=AssertionError("infrastructure must stay offline"))
    monkeypatch.setattr(main, "dotenv_values", forbidden)
    monkeypatch.setattr(main, "enrich_domains", forbidden)
    assert main.main(["--benchmark-summary", "run-history"]) == 0
    output = capsys.readouterr().out
    assert (
        "| example.com | 10.00 | 2.00 | 20.00 | N/A |" in output
        and "| 0.30 | 0.50 |" in output
    )
    assert str(tmp_path) not in output and path.read_bytes() == before
    forbidden.assert_not_called()

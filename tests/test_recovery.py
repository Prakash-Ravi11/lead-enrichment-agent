import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_verify import BASE, block, ceo, link, page
from test_verify import saved as saved

import main
import recovery
from browse import PageAttempt, PageFailure, page_key
from extract import ExtractionIssue, ExtractionSettings, SupportedTextClaim, UsageStats
from extraction_evidence import select_evidence
from groq_provider import ProviderFailure
from recovery import (
    RecoverySettings,
    RecoveryUsage,
    rank_discovery,
    recover_domain,
    recover_saved,
)
from verify import verify_domain

LLM = ExtractionSettings()


def run(saved, *, dry_run=True, site_factory=None, provider=None, settings=None):
    record, crawl, _ = saved
    return asyncio.run(
        recover_domain(
            verify_domain(record, crawl),
            record,
            crawl,
            settings or RecoverySettings(),
            LLM,
            dry_run=dry_run,
            site_factory=site_factory,
            provider=provider,
        )
    )


class LocalSite:
    def __init__(self, pages):
        self.pages = {url: iter(outcomes) for url, outcomes in pages.items()}
        self.calls = []
        self.closed = False

    @asynccontextmanager
    async def open(self, company, _timeout):
        assert company == "example.com"
        try:
            yield self
        finally:
            self.closed = True

    async def read(self, url):
        assert page_key(url) not in self.prior_pages
        self.calls.append(url)
        outcome = next(self.pages[url])
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def frontier(crawl, *paths):
    for path, label in paths:
        crawl.discovered_links.append(
            link(BASE + "/about", BASE + path, label, "first_party")
        )


def test_saved_excluded_audience_is_recovered_without_network(saved):
    record, crawl, ids = saved
    record.target_audience = None
    record.selection = select_evidence(crawl, 550).stats
    assert ids["audience"] not in select_evidence(crawl, 550).selected
    result, evidence = run(saved)
    assert result.target_audience.text == "Developers and enterprise support teams"
    assert ids["audience"] in result.target_audience.evidence_ids
    assert result.confidence_score == 1 and result.original_confidence_score == 0.8
    assert (
        not evidence.pages and result.usage_accounting["additional"].api_requests == 0
    )
    assert result.overview.first == record.overview.first


def test_selected_but_uncited_modularity_is_rechecked(saved):
    record, crawl, ids = saved
    about = crawl.pages[0]
    about.evidence.append(
        block(
            "modular",
            "The platform offers a modular architecture for routing support calls in real time.",
        )
    )
    record.selection = select_evidence(crawl, 10_000).stats
    record.overview.second = SupportedTextClaim(
        text="The platform offers a modular architecture for routing support calls in real time.",
        evidence_ids=[ids["routing"]],
    )
    result, _ = run(saved)
    assert result.overview.second.text == record.overview.second.text
    recovered = next(
        item for item in result.field_provenance if item.field == "overview.second"
    )
    assert (
        recovered.action == "revisit_rejected_candidate"
        and recovered.outcome == "supported"
    )
    assert any(
        ref.original_id == "modular"
        for ref in result.evidence
        if ref.id in recovered.evidence_ids
    )


def test_recovery_keeps_a_verified_sentence_from_an_incomplete_pair(saved):
    record, crawl, _ = saved
    first = record.overview.first
    record.overview = None
    record.issues.append(
        ExtractionIssue(
            field="overview.first",
            code="incomplete_overview",
            message="The other overview slot was withheld",
            proposed=first.text,
            evidence_ids=first.evidence_ids,
        )
    )
    initial = verify_domain(record, crawl)
    assert not initial.overview
    result, _ = run(saved)
    assert result.overview.first == first
    assert any(
        item.action == "revisit_rejected_candidate" and item.final == first.text
        for item in result.field_provenance
    )


@pytest.mark.parametrize("heading", ["Open development", "Customer testimonials"])
def test_recovery_uses_a_complementary_product_statement(saved, heading):
    record, crawl, ids = saved
    record.overview.second = SupportedTextClaim(
        text="It guarantees zero dropped calls for all support teams.",
        evidence_ids=[ids["routing"]],
    )
    record.evidence = []
    source = "Example is built in the open so developers can inspect its implementation and contribute changes."
    about = crawl.pages[0]
    about.evidence[1].text = "Read about deployment options."
    about.evidence.append(block("development", source, headings=[heading]))
    initial = verify_domain(record, crawl)
    assert (
        initial.overview.first == record.overview.first
        and initial.overview.second is None
    )

    result, _ = run(saved)
    assert result.overview.first == record.overview.first
    if heading == "Open development":
        assert result.overview.second.text == source
        assert any(
            r.reason_codes == ["grounded_company_description"] and r.value == source
            for r in result.claims
        )
    else:
        assert result.overview.second is None


def test_recovery_keeps_the_fact_in_a_sentence_with_a_promotional_appositive(saved):
    record, crawl, ids = saved
    record.evidence = []
    record.overview.second = SupportedTextClaim(
        text="It guarantees no service outages.", evidence_ids=[ids["routing"]]
    )
    crawl.pages[0].evidence[
        1
    ].text = "Example offers a hosted database for event logs, the world's most trusted audit trail."
    result, _ = run(saved)
    assert (
        result.overview.second.text
        == "Example offers a hosted database for event logs."
    )


@pytest.mark.parametrize(
    ("organization", "caption", "accepted"),
    [
        ("Example", "Co-founder, CEO", True),
        ("Example", "Co-founder / CTO", True),
        ("Northbank", "Co-founder, CEO", False),
        ("Example", "former Co-founder, CEO", False),
    ],
)
def test_named_team_card_recovers_only_current_roles_at_the_target(
    saved, organization, caption, accepted
):
    record, crawl, _ = saved
    record.leadership = []
    path = "/company/about"
    crawl.pages[1] = page(
        path,
        [
            block(
                "founder",
                f"Dana Hart {caption}",
                path=path,
                headings=[
                    "Building better tools",
                    f"Meet the team behind {organization}",
                ],
                label="Dana Hart",
            )
        ],
    )
    result, _ = run(saved)
    assert [(x.name, x.title) for x in result.leadership] == (
        [("Dana Hart", caption)] if accepted else []
    )


def test_direct_market_statement_recovered_from_customer_index(saved):
    record, crawl, _ = saved
    record.target_audience = None
    crawl.pages[0].evidence[2].text = "Plans include standard billing details."
    audience = "From small businesses to global enterprises, Example enables organizations to route support calls"
    crawl.pages.append(
        page(
            "/customers",
            [
                block(
                    "market",
                    audience,
                    path="/customers",
                    headings=["Our Customers"],
                )
            ],
        )
    )
    result, _ = run(saved)
    assert result.target_audience.text == audience


def test_recovery_prefers_product_description_to_supported_adoption_metric(saved):
    record, crawl, ids = saved
    metric = "Example is used by 98% of Fortune 500 companies."
    crawl.pages[0].evidence[3].text = metric
    record.evidence = []
    record.overview = None
    record.issues.append(
        ExtractionIssue(
            field="overview.first",
            code="incomplete_overview",
            message="The other overview slot was withheld",
            proposed=metric,
            evidence_ids=[ids["numbers"]],
        )
    )
    result, _ = run(saved)
    assert (
        result.overview.first.text
        == "Example provides a cloud platform for routing support calls."
    )


def test_saved_role_recovers_observed_personal_link(saved):
    record, _, _ = saved
    record.leadership = []
    result, _ = run(saved)
    assert [
        (person.name, person.title, person.linkedin_url) for person in result.leadership
    ] == [("Nia Chen", "CEO", "https://linkedin.com/in/nia-chen/")]
    assert [item.field for item in result.field_provenance][-2:] == [
        "leadership",
        "leadership.linkedin",
    ]


def test_link_ranking_distinguishes_biography_from_generic_or_unsafe_links(saved):
    _, crawl, _ = saved
    frontier(
        crawl,
        ("/about", "About"),
        ("/company/team", "Leadership"),
        ("/blog/series-c", "Series C"),
        ("/docs/working-with-your-team", "Your team"),
    )
    crawl.discovered_links += [
        link(BASE + "/about", url, "Nia Chen - Executive biography", "first_party")
        for url in (
            "https://outside.org/team",
            "http://127.0.0.1/",
            "javascript:alert(1)",
        )
    ]
    ranked = rank_discovery(
        crawl, ["leadership"], ["Nia Chen"], {page_key(BASE + "/about")}
    )
    assert ranked[0][:2] == (BASE + "/company/team", "leadership")
    assert [value[0] for value in ranked] == [
        BASE + "/company/team",
        BASE + "/blog/series-c",
    ]


def test_discovery_reuses_saved_links_and_re_ranks_a_new_biography(saved):
    record, crawl, _ = saved
    crawl.pages[1].evidence.clear()
    record.evidence = []
    record.leadership = []
    frontier(crawl, ("/press", "Press and media"))
    discovered = link(
        BASE + "/press",
        BASE + "/company/leadership/nova-lane",
        "Nova Lane Executive biography",
        "first_party",
    )
    news = page(
        "/press",
        [
            block(
                "press",
                "Read the executive biographies for our company.",
                path="/press",
                links=[discovered],
            )
        ],
    )
    bio_path = "/company/leadership/nova-lane"
    bio = page(
        bio_path,
        [
            ceo(
                "nova",
                "Nova Lane",
                "Nova Lane, Example's CEO, leads the company.",
                path=bio_path,
                url="https://linkedin.com/in/nova-lane/",
            )
        ],
    )
    local = LocalSite({BASE + "/press": [news], BASE + bio_path: [bio]})
    result, evidence = run(saved, dry_run=False, site_factory=local.open)
    assert local.calls == [BASE + "/press", BASE + bio_path] and local.closed
    assert evidence.pages_attempted == evidence.pages_successful == 2
    assert result.leadership[0].name == "Nova Lane" and result.leadership[
        0
    ].linkedin_url.endswith("/nova-lane/")
    assert result.usage_accounting["additional"].api_requests == 0


@pytest.mark.parametrize(
    "section,body",
    [
        ("Investors", "Avery Gray, founder of Northbank, backs Example."),
        ("Testimonials", "Avery Gray, Example's CEO, appreciates the service."),
        ("Leadership", "Avery Gray was CEO of Example until 2022."),
    ],
)
def test_saved_recovery_excludes_external_or_historical_people(saved, section, body):
    record, crawl, _ = saved
    record.leadership = []
    crawl.pages[1].evidence.clear()
    item = block(
        "external", body, path="/company/team", headings=[section], label="Avery Gray"
    )
    crawl.pages.append(page("/company/team", [item]))
    result, _ = run(saved)
    assert not result.leadership
    assert result.target_audience and result.overview.first


def test_public_contact_recovery_deduplicates_and_preserves_classification(saved):
    record, _, _ = saved
    record.emails = []
    result, _ = run(saved)
    assert [(item.address, item.category) for item in result.emails] == [
        ("hello@example.com", "general")
    ]


def test_no_repeated_page_or_historical_homepage_and_transient_retry(saved):
    record, crawl, _ = saved
    record.leadership[0].linkedin_url = None
    record.leadership[0].linkedin_source = None
    crawl.pages[1].evidence[0].links.clear()
    crawl.pages[1].discovered_links.clear()
    frontier(
        crawl,
        ("/", "Homepage"),
        ("/press", "Press and media"),
        ("/press/", "Press and media"),
    )
    crawl.attempts.append(
        PageAttempt(url=BASE + "/", reason="Homepage", attempt=1, outcome="success")
    )
    press = page(
        "/press",
        [block("press", "Our newsroom has public resource links.", path="/press")],
    )
    local = LocalSite(
        {
            BASE + "/press": [
                PageFailure("timeout", "Temporary wait", retryable=True),
                press,
            ]
        }
    )
    result, evidence = run(saved, dry_run=False, site_factory=local.open)
    assert local.calls == [BASE + "/press"] * 2
    assert (
        result.usage_accounting["additional"].pages_attempted == 1
        and len(evidence.attempts) == 2
    )
    assert result.usage_accounting["combined"].pages_attempted == 2
    assert result.stop_reason == "no_improvement"


def test_recovery_page_budget_stops_following_new_links(saved):
    record, crawl, _ = saved
    record.leadership = []
    crawl.pages[1].evidence.clear()
    frontier(
        crawl, ("/company/leadership", "Leadership"), ("/company/people", "People")
    )
    first = page(
        "/company/leadership",
        [
            block(
                "title",
                "Leadership information coming soon.",
                path="/company/leadership",
            )
        ],
    )
    local = LocalSite({first.source_url: [first]})
    result, evidence = run(
        saved,
        dry_run=False,
        site_factory=local.open,
        settings=RecoverySettings(max_pages=1),
    )
    assert local.calls == [first.source_url] and evidence.pages_attempted == 1
    assert result.stop_reason == "page_budget"


def test_recovery_deadline_closes_stalled_site(saved):
    record, crawl, _ = saved
    record.leadership = []
    crawl.pages[1].evidence.clear()
    frontier(crawl, ("/company/leadership", "Leadership"))
    local = LocalSite({})

    async def stalled(url):
        local.calls.append(url)
        await asyncio.sleep(10)

    local.read = stalled
    result, evidence = run(
        saved,
        dry_run=False,
        site_factory=local.open,
        settings=RecoverySettings(deadline_seconds=0.25),
    )
    assert result.stop_reason == "deadline" and local.closed
    assert len(evidence.attempts) == 1 and evidence.attempts[0].outcome == "failed"


def test_combined_budget_preserves_fresh_allowances():
    base = RecoveryUsage(pages_attempted=6, api_requests=2)
    assert RecoverySettings().limits(base) == (3, 2)
    assert RecoverySettings(fresh_budget=True).limits(base) == (0, 0)
    assert RecoverySettings(fresh_budget=True).limits(
        RecoveryUsage(pages_attempted=4, api_requests=1)
    ) == (2, 1)


class FakeGroq:
    def __init__(self, answers, token_limit=8000):
        self.answers = iter(answers)
        self.budget = SimpleNamespace(token_limit=token_limit, wait_seconds=0.0)
        self.requests = []

    def complete(self, request, *, deadline):
        assert deadline > recovery.monotonic()
        self.requests.append(request)
        answer = next(self.answers)
        if isinstance(answer, Exception):
            self.budget.wait_seconds += 0.5
            raise answer
        content, tokens = (
            answer,
            {
                "model": LLM.model,
                "input_tokens": 34,
                "output_tokens": 12,
                "total_tokens": 46,
            },
        )
        return json.dumps(content), tokens


def target_setup(saved):
    record, crawl, _ = saved
    record.leadership = []
    record.target_audience = None
    a = crawl.pages[0].evidence[2]
    a.text = "Healthcare organizations with incoming patient support calls are the intended users by design."
    record.evidence = []
    corpus = select_evidence(crawl, 10_000)
    key = next(
        item.id for item in corpus.sources.values() if item.original_id == "audience"
    )
    return key


def test_targeted_request_uses_only_unresolved_schema_and_revalidates(saved):
    key = target_setup(saved)
    provider = FakeGroq(
        [
            {
                "target_audience": {
                    "text": "Healthcare organizations with incoming patient support calls",
                    "evidence_ids": [key],
                }
            }
        ]
    )
    result, _ = run(saved, dry_run=False, provider=provider)
    request = provider.requests[0]
    schema = request.response_format["json_schema"]["schema"]
    assert list(schema["properties"]) == ["target_audience"]
    assert result.target_audience and result.target_audience.evidence_ids == [key]
    assert result.usage_accounting["additional"].total_tokens == 46


def test_targeted_request_rejects_foreign_citations(saved):
    target_setup(saved)
    provider = FakeGroq(
        [
            {
                "target_audience": {
                    "text": "Healthcare buyers",
                    "evidence_ids": ["feed00000000.e9"],
                }
            }
        ]
    )
    result, _ = run(saved, dry_run=False, provider=provider)
    assert result.target_audience is None
    assert any(action.outcome == "rejected" for action in result.actions)


def test_targeted_rate_limit_retry_and_usage_accounting(saved):
    key = target_setup(saved)
    provider = FakeGroq(
        [
            ProviderFailure("rate_limit", "Rate limit", retry=True, attempted=True),
            {
                "target_audience": {
                    "text": "Healthcare organizations with incoming patient support calls",
                    "evidence_ids": [key],
                }
            },
        ]
    )
    result, _ = run(saved, dry_run=False, provider=provider)
    assert result.target_audience and len(provider.requests) == 2
    assert result.usage_accounting["additional"].api_requests == 2
    assert result.usage_accounting["additional"].rate_wait_seconds == 0.5
    assert result.usage_accounting["combined"].api_requests == 3


def test_targeted_token_budget_blocks_request(saved):
    target_setup(saved)
    provider = FakeGroq([], token_limit=120)
    result, _ = run(saved, dry_run=False, provider=provider)
    assert result.stop_reason == "token_budget"
    assert (
        not provider.requests
        and result.usage_accounting["additional"].api_requests == 0
    )


def test_identical_successful_request_is_not_repeated(saved):
    target_setup(saved)
    record, crawl, _ = saved
    state = recovery._begin(
        verify_domain(record, crawl), record, crawl, recovery.monotonic() + 20
    )
    recovery._deterministic(state)
    provider = FakeGroq([{"target_audience": None}])
    usage = UsageStats(requested_model=LLM.model)
    assert (
        recovery._target(state, LLM, provider, 2, usage, None)
        == "targeted_pass_complete"
    )
    assert recovery._target(state, LLM, provider, 2, usage, None) == "duplicate_request"
    assert len(provider.requests) == 1


def test_recovery_declines_generated_or_ambiguous_linkedin(saved):
    record, crawl, _ = saved
    employee = crawl.pages[1].evidence[0]
    employee.links.append(
        link(
            BASE + "/team",
            "https://linkedin.com/in/another-nia/",
            "Nia Chen",
            "linkedin",
        )
    )
    record.leadership[0].linkedin_url = "https://linkedin.com/in/generated-nia/"
    result, _ = run(saved)
    assert result.leadership[0].linkedin_url is None
    assert any(
        item.field == "leadership.linkedin" and item.outcome == "ambiguous"
        for item in result.field_provenance
    )


@pytest.mark.parametrize(
    ("heading", "anchor", "expected"),
    [
        ("Nia Chen", "Connect with Nia on LinkedIn", True),
        ("Lia Chen", "Connect with Nia on LinkedIn", False),
        ("Nia Chen", "Connect with Lia on LinkedIn", False),
    ],
)
def test_separate_named_biography_recovers_only_its_observed_profile(
    saved, heading, anchor, expected
):
    record, crawl, ids = saved
    record.leadership[0].linkedin_url = None
    record.leadership[0].linkedin_source = None
    crawl.pages[1].evidence[0].links.clear()
    bio_path = "/press/biographies"
    profile = "https://www.linkedin.com/in/niachen"
    biography = block(
        "bio",
        "Nia leads product development.",
        path=bio_path,
        headings=[heading],
        links=[link(BASE + bio_path, profile, anchor, "linkedin")],
    )
    crawl.pages.append(page(bio_path, [biography]))
    provider = FakeGroq([])
    result, _ = run(saved, dry_run=False, provider=provider)
    leader = result.leadership[0]
    assert leader.linkedin_url == (profile if expected else None)
    assert leader.evidence_ids == [ids["employee"]]
    assert not provider.requests
    if expected:
        assert any(ref.original_id == "bio" for ref in result.evidence)


@pytest.mark.parametrize(
    ("editorial", "heading", "expected"),
    [
        ("Example", "News", True),
        ("Independent", "News", False),
        ("Example", "Testimonials", False),
    ],
)
def test_corporate_editorial_can_explicitly_name_its_ceo(
    saved, editorial, heading, expected
):
    record, crawl, _ = saved
    record.leadership.clear()
    crawl.pages.pop(1)
    path = "/news/announcement"
    crawl.pages.append(
        page(
            path,
            [
                block(
                    "masthead",
                    f"{editorial} Editorial Team \u2022 August 12",
                    path=path,
                ),
                block(
                    "announcement",
                    'Example had no marketing department, and we were organizing an event. As our CEO Nia Chen wrote afterward: "The response far exceeded our expectations and encouraged us to plan another public event."',
                    path=path,
                    headings=[heading],
                ),
            ],
        )
    )
    result, _ = run(saved)
    if expected:
        assert result.leadership[0].name == "Nia Chen"
        assert result.leadership[0].title == "CEO"
        assert len(result.leadership[0].evidence_ids) == 2
    else:
        assert not result.leadership


@pytest.mark.parametrize("employment_confirmed", [True, False])
def test_named_author_title_requires_explicit_company_employment(
    saved, employment_confirmed
):
    record, crawl, _ = saved
    record.leadership.clear()
    crawl.pages.pop(1)
    path = "/blog/release"
    bio = "/blog/authors/nia"
    label = "Nia Chen CEO and Co-Founder"
    company = "Example" if employment_confirmed else "Northwind"
    crawl.pages.extend(
        [
            page(
                path,
                [
                    block(
                        "byline",
                        f"June 4 · 3 minute read {label}",
                        path=path,
                        links=[
                            link(BASE + path, BASE + bio, label, "first_party"),
                        ],
                    ),
                    block(
                        "disclosure",
                        f"I work at {company} because we build in the open.",
                        path=path,
                    ),
                ],
            ),
            page(
                bio,
                [
                    block(
                        "bio",
                        "CEO and Co-Founder GitHub",
                        path=bio,
                        headings=["Example Blog", "Nia Chen"],
                        links=[
                            link(
                                BASE + bio,
                                "https://github.com/example-user",
                                "GitHub",
                                "external",
                            )
                        ],
                    )
                ],
            ),
        ]
    )
    result, _ = run(saved)
    if employment_confirmed:
        assert result.leadership[0].name == "Nia Chen"
        assert result.leadership[0].title == "CEO and Co-Founder"
        assert len(result.leadership[0].evidence_ids) == 3
    else:
        assert not result.leadership


def test_conflicting_new_source_can_reduce_coverage(saved):
    record, crawl, _ = saved
    employee = crawl.pages[1].evidence[0]
    employee.links.clear()
    record.leadership[0].linkedin_url = None
    record.leadership[0].linkedin_source = None
    frontier(crawl, ("/company/leadership", "Executive leadership"))
    path = "/company/leadership"
    item = page(
        path,
        [
            ceo(
                "new",
                "Nova Lane",
                "Nova Lane, Example's CEO, leads the company.",
                path=path,
            )
        ],
    )
    local = LocalSite({item.source_url: [item]})
    result, _ = run(saved, dry_run=False, site_factory=local.open)
    assert result.confidence_score < result.original_confidence_score
    assert not result.leadership and result.overview.first and result.emails
    assert any(action.outcome == "conflicting" for action in result.field_provenance)


def test_completed_domain_does_not_browse_or_request(saved):
    forbidden = Mock(side_effect=AssertionError("No recovery is required"))
    result, evidence = run(saved, dry_run=False, site_factory=forbidden)
    assert result.stop_reason == "no_outstanding_issues" and not evidence.attempts
    forbidden.assert_not_called()


def test_missing_credentials_allow_offline_recovery_and_other_domains(
    saved, monkeypatch
):
    record, crawl, _ = saved
    record.target_audience = None
    data = verify_domain(record, crawl).model_dump(mode="json")
    forbidden = Mock(side_effect=AssertionError("No browser is allowed"))
    monkeypatch.setattr(recovery, "async_playwright", forbidden)
    results = asyncio.run(
        recover_saved(
            [data, {"domain": "broken.org"}],
            [record.model_dump(mode="json")],
            [crawl.model_dump(mode="json")],
            RecoverySettings(),
            LLM,
            dry_run=False,
            domains=None,
            provider_name="groq",
            confirmed=True,
        )
    )
    assert results[0].target_audience and results[0].confidence_score == 1
    assert results[1].status == "failed" and results[1].stop_reason == "invalid_input"
    assert results[0].usage_accounting["additional"].api_requests == 0
    forbidden.assert_not_called()


def test_cli_recovery_dry_run_never_loads_private_config_or_network(
    saved, tmp_path, monkeypatch
):
    record, crawl, _ = saved
    record.target_audience = None
    verified = verify_domain(record, crawl)
    baseline, source, evidence, plan = (
        tmp_path / name
        for name in ("verified.json", "extracted.json", "crawl.json", "plan.json")
    )
    for path, item in ((baseline, verified), (source, record), (evidence, crawl)):
        main.write_results(path, [item])
    preserved = [path.read_bytes() for path in (baseline, source, evidence)]
    forbidden = Mock(side_effect=AssertionError("Recovery dry-run must be offline"))
    monkeypatch.setattr(main, "dotenv_values", forbidden)
    monkeypatch.setattr(recovery, "GroqProvider", forbidden)
    monkeypatch.setattr(recovery, "async_playwright", forbidden)
    args = [
        "--recover-only",
        "--dry-run",
        "--input",
        str(baseline),
        "--extraction",
        str(source),
        "--evidence",
        str(evidence),
        "--output",
        str(plan),
    ]
    assert main.main(args) == 0
    result = json.loads(plan.read_bytes())["domains"][0]
    assert (
        result["dry_run"]
        and result["usage_accounting"]["additional"]["api_requests"] == 0
    )
    assert preserved == [path.read_bytes() for path in (baseline, source, evidence)]
    forbidden.assert_not_called()

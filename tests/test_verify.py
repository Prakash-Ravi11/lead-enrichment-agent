import json
import socket
from unittest.mock import Mock

import httpx
import pytest

import extract
import main
from browse import DiscoveredLink, DomainResult, EvidenceBlock, PageSnapshot
from confidence import score_coverage
from extract import (
    ExtractionRecord,
    Overview,
    ResolvedEmail,
    ResolvedLeader,
    SupportedTextClaim,
    UsageStats,
)
from extraction_evidence import select_evidence
from verify import _classify_email, verify_domain, verify_saved

BASE = "https://example.com"


def link(source, url, label, kind):
    return DiscoveredLink(
        source_url=source, url=url, text=label, kind=kind, in_navigation=False
    )


def block(identifier, text, *, path="/about", headings=None, label="", links=None):
    headings = headings or ["About Example"]
    return EvidenceBlock(
        id=identifier,
        source_url=BASE + path,
        section_heading=headings[-1],
        heading_hierarchy=headings,
        context_kind="card" if label else "section",
        context_label=label,
        text=text,
        links=links or [],
    )


def page(path, blocks, title="Example"):
    return PageSnapshot(
        requested_url=BASE + path,
        source_url=BASE + path,
        title=title,
        status_code=200,
        evidence=blocks,
        discovered_links=[item for child in blocks for item in child.links],
    )


def ceo(identifier, name, text, *, path="/team", url=None):
    links = [link(BASE + path, url, name, "linkedin")] if url else []
    return block(
        identifier,
        text,
        path=path,
        headings=["Our leadership", name],
        label=name,
        links=links,
    )


@pytest.fixture
def saved():
    description = block(
        "description", "Example provides a cloud platform for routing support calls."
    )
    routing = block(
        "routing", "The platform routes calls to support agents in real time."
    )
    audience = block(
        "audience",
        "Example is built for software developers and enterprise support teams.",
    )
    numbers = block(
        "numbers",
        "Automated response latency stays under 500 ms during normal operation.",
    )
    employee = ceo(
        "employee",
        "Nia Chen",
        "Nia Chen, Example's CEO, leads the company.",
        url="https://linkedin.com/in/nia-chen/",
    )
    address = "hello@example.com"
    mail = link(BASE + "/contact", f"mailto:{address}", "General inquiries", "mailto")
    contact = block(
        "contact",
        "Contact Example for general inquiries.",
        path="/contact",
        headings=["Contact"],
        links=[mail],
    )
    crawl = DomainResult(
        domain="example.com",
        status="complete",
        pages=[
            page("/about", [description, routing, audience, numbers]),
            page("/team", [employee]),
            page("/contact", [contact]),
        ],
    )
    prepared = select_evidence(crawl, 10_000)
    ids = {ref.original_id: ref.id for ref in prepared.sources.values()}
    observed_email = next(
        item for item in prepared.observed_in_crawl.values() if item.kind == "email"
    )
    profile = next(
        item for item in prepared.observed_in_crawl.values() if item.kind == "linkedin"
    )
    record = ExtractionRecord(
        domain=crawl.domain,
        status="complete",
        selection=prepared.stats,
        overview=Overview(
            first=SupportedTextClaim(
                text=description.text, evidence_ids=[ids["description"]]
            ),
            second=SupportedTextClaim(text=routing.text, evidence_ids=[ids["routing"]]),
        ),
        target_audience=SupportedTextClaim(
            text=audience.text, evidence_ids=[ids["audience"]]
        ),
        emails=[ResolvedEmail(address=address, source=observed_email)],
        leadership=[
            ResolvedLeader(
                name="Nia Chen",
                title="CEO",
                evidence_ids=[ids["employee"]],
                linkedin_url=profile.value,
                linkedin_source=profile,
            )
        ],
        evidence=list(prepared.sources.values()),
        usage=UsageStats(
            requested_model="openai/gpt-oss-120b",
            model="openai/gpt-oss-120b",
            attempts=1,
            attempts_with_reported_usage=1,
            input_tokens=160,
            output_tokens=90,
            total_tokens=250,
            duration_seconds=2.125,
        ),
    )
    return record, crawl, ids


def checked(result, field):
    return next(claim for claim in result.claims if claim.field == field)


def add_leader(record, crawl, evidence, name, title):
    crawl.pages.append(page("/company/team", [evidence]))
    identifier = next(
        ref.id
        for ref in select_evidence(crawl, 10_000).sources.values()
        if ref.original_id == evidence.id
    )
    record.leadership.append(
        ResolvedLeader(
            name=name,
            title=title,
            evidence_ids=[identifier],
            linkedin_url=None,
            linkedin_source=None,
        )
    )
    return identifier


def test_all_supported_fields_and_preserved_usage(saved):
    record, crawl, _ = saved
    result = verify_domain(record, crawl)
    assert result.confidence_score == 1.0
    assert result.status == "complete" and not result.recovery_queue
    assert (
        result.overview.first == record.overview.first
        and result.overview.second == record.overview.second
    )
    assert result.target_audience == record.target_audience
    assert result.emails[0].category == "general" and result.emails[0].business_contact
    assert result.leadership[0].linkedin_url == "https://linkedin.com/in/nia-chen/"
    assert result.usage == record.usage


@pytest.mark.parametrize(
    "unsupported",
    [
        "Response latency is under 250 ms during normal operation.",
        "Automated response latency is capped at 500 percent during normal operation.",
        "Automated response latency is exactly 500 ms during normal operation.",
    ],
)
def test_unsupported_number_or_unit_preserves_other_sentence(saved, unsupported):
    record, crawl, ids = saved
    record.overview.second = SupportedTextClaim(
        text=unsupported, evidence_ids=[ids["numbers"]]
    )
    result = verify_domain(record, crawl)
    assert result.overview.first and result.overview.second is None
    assert result.confidence_breakdown.overview.score == 0.5
    check = checked(result, "overview.second")
    assert (
        check.reason_codes == ["uncorroborated_numeric_claim"]
        and check.sources[0].source_url == BASE + "/about"
    )
    assert result.recovery_queue[0].field == "overview"


def test_exact_qualified_numeric_claim_is_supported(saved):
    record, crawl, ids = saved
    record.overview.second = SupportedTextClaim(
        text="Automated response latency stays under 500 ms during normal operation.",
        evidence_ids=[ids["numbers"]],
    )
    assert verify_domain(record, crawl).overview.second is not None


@pytest.mark.parametrize(
    "sentence,expected",
    [
        (
            "Example provides a cloud platform for routing support calls.",
            "repetitive_overview_sentence",
        ),
        (
            "Zenith provides a cloud platform for routing support calls.",
            "uncorroborated_company_subject",
        ),
    ],
)
def test_repetitive_or_unrelated_overview_is_not_accepted(saved, sentence, expected):
    record, crawl, ids = saved
    record.overview.second = SupportedTextClaim(
        text=sentence, evidence_ids=[ids["description"]]
    )
    result = verify_domain(record, crawl)
    assert result.overview.first and result.overview.second is None
    assert checked(result, "overview.second").reason_codes == [expected]


def test_existing_id_with_tampered_text_is_rejected(saved):
    record, crawl, ids = saved
    next(
        ref for ref in record.evidence if ref.id == ids["description"]
    ).text = "Invented company statement"
    result = verify_domain(record, crawl)
    assert result.overview.first is None and result.overview.second
    assert checked(result, "overview.first").reason_codes == ["citation_mismatch"]


def test_overview_rejects_paraphrase_that_adds_to_same_capability(saved):
    record, crawl, ids = saved
    source = crawl.pages[0].evidence[0]
    first = "Example is a platform that simplifies the call routing lifecycle."
    second = "Example simplifies the call routing lifecycle and streamlines collaboration to help service teams respond faster."
    source.text = f"{first} {second}"
    record.evidence = []
    record.overview.first = SupportedTextClaim(
        text=first, evidence_ids=[ids["description"]]
    )
    record.overview.second = SupportedTextClaim(
        text=second, evidence_ids=[ids["description"]]
    )
    result = verify_domain(record, crawl)
    assert result.overview.first and result.overview.second is None
    assert checked(result, "overview.second").reason_codes == [
        "repetitive_overview_sentence"
    ]


def test_overview_scale_tail_does_not_make_repeated_capabilities_distinct(saved):
    record, crawl, ids = saved
    record.evidence = []
    first = "Example provides workflow automation with alerting, tracing and routing."
    second = "It offers alerting, tracing and routing to scale thousands of requests."
    crawl.pages[0].evidence[0].text = f"{first} {second}"
    for slot, text in (("first", first), ("second", second)):
        setattr(
            record.overview,
            slot,
            SupportedTextClaim(text=text, evidence_ids=[ids["description"]]),
        )
    result = verify_domain(record, crawl)
    assert result.overview.first and result.overview.second is None
    assert checked(result, "overview.second").reason_codes == [
        "repetitive_overview_sentence"
    ]


def test_overview_recognizes_exact_company_domain_as_subject(saved):
    record, crawl, _ = saved
    record.overview.first.text = (
        "Example.com provides a cloud platform for routing support calls."
    )
    assert verify_domain(record, crawl).overview.first == record.overview.first


@pytest.mark.parametrize(
    "path,heading,text,reason",
    [
        (
            "/company",
            "Our team",
            "Our engineering team includes software engineers and architects from other firms.",
            "internal_team_context",
        ),
        (
            "/customer-stories",
            "Filter customer stories",
            "Industry Software Persona Developer Use Case APIs.",
            "customer_story_filter",
        ),
        (
            "/customers",
            "Customer testimonials",
            "Avery Gray uses the product as a software developer at Northbank.",
            "external_audience_context",
        ),
    ],
)
def test_wrong_audience_context(saved, path, heading, text, reason):
    record, crawl, _ = saved
    crawl.pages.append(
        page(path, [block("wrong", text, path=path, headings=[heading])])
    )
    full = select_evidence(crawl, 10_000)
    ref = next(value for value in full.sources.values() if value.original_id == "wrong")
    record.target_audience.evidence_ids = [ref.id]
    result = verify_domain(record, crawl)
    assert result.target_audience is None and checked(
        result, "target_audience"
    ).reason_codes == [reason]
    assert result.overview.first and result.emails


def test_missing_audience_segment_surfaces_excluded_evidence(saved):
    record, crawl, ids = saved
    purchase = block(
        "enterprise",
        "Request an enterprise trial account for your organization.",
        path="/sales",
        headings=["Enterprise trials"],
    )
    crawl.pages.append(page("/sales", [purchase]))
    prepared = select_evidence(crawl, 750)
    source = next(
        ref for ref in prepared.sources.values() if ref.original_id == "enterprise"
    )
    record.selection = prepared.stats
    record.target_audience = SupportedTextClaim(
        text="Developers and enterprises building support software.",
        evidence_ids=[source.id],
    )
    result = verify_domain(record, crawl)
    check = checked(result, "target_audience")
    assert check.status == "needs_review" and check.reason_codes == [
        "uncited_audience_segment"
    ]
    need = next(
        item for item in result.recovery_queue if item.field == "target_audience"
    )
    assert any(
        ref.evidence_id == ids["audience"] and ref.selection == "excluded"
        for ref in need.available_evidence
    )
    assert need.root_cause == "evidence_excluded_during_preprocessing"


@pytest.mark.parametrize(
    "address,category",
    [
        ("info-jp@example.com", "general"),
        ("sales@example.com", "sales"),
        ("partners@example.com", "partnerships"),
        ("help@example.com", "support"),
        ("careers@example.com", "careers"),
        ("security@example.com", "security"),
        ("legal@example.com", "legal"),
        ("privacy@example.com", "privacy"),
        ("abuse@example.com", "abuse"),
        ("help-events@example.com", "events"),
        ("press@example.com", "other"),
    ],
)
def test_email_classification(address, category):
    assert _classify_email(address, "") == category


def test_email_normalization_deduplication_and_rejection(saved):
    record, crawl, _ = saved
    original = record.emails[0]
    record.emails = [
        original.model_copy(update={"address": " hello@EXAMPLE.COM "}),
        original,
        original.model_copy(update={"address": "fabricated@example.com"}),
    ]
    result = verify_domain(record, crawl)
    assert [email.address for email in result.emails] == ["hello@example.com"]
    assert result.confidence_breakdown.emails.score == 1.0
    assert any(check.reason_codes == ["unobserved_email"] for check in result.claims)


@pytest.mark.parametrize(
    "section,text,title,code",
    [
        (
            "Investors",
            "Avery Gray, founder of Northbank, backs Example.",
            "Founder",
            "external_attribution",
        ),
        (
            "Testimonials",
            "Avery Gray, Example's CEO, appreciates the product.",
            "CEO",
            "external_attribution",
        ),
        (
            "Leadership",
            "Avery Gray was CEO of Example until 2022.",
            "CEO",
            "historical_role",
        ),
        (
            "Leadership",
            "Avery Gray, Chief Technology Officer at Northbank, advises Example.",
            "Chief Technology Officer",
            "different_organization",
        ),
        (
            "Founders",
            "Avery Gray, Example's co-founder, started the company.",
            "CEO",
            "no_person_role_company_link",
        ),
    ],
)
def test_invalid_current_roles_do_not_receive_credit(saved, section, text, title, code):
    record, crawl, _ = saved
    record.leadership = []
    evidence = block(
        "candidate", text, path="/company/team", headings=[section], label="Avery Gray"
    )
    add_leader(record, crawl, evidence, "Avery Gray", title)
    result = verify_domain(record, crawl)
    assert not result.leadership and result.confidence_breakdown.leadership.score == 0.0
    assert checked(result, "leadership").reason_codes == [code]


def test_unicode_title_and_cofounder_relationships(saved):
    record, crawl, _ = saved
    record.leadership = []
    for i, name in enumerate(("Avery Gray", "Jordan Singh")):
        ref = block(
            f"founder-{i}",
            f"{name}, Example's co-founder, built the platform.",
            path="/company/team",
            headings=["Founders"],
            label=name,
        )
        if i:
            crawl.pages[-1].evidence.append(ref)
            key = next(
                b.id
                for b in select_evidence(crawl, 10_000).sources.values()
                if b.original_id == ref.id
            )
            record.leadership.append(
                ResolvedLeader(
                    name=name,
                    title="Co‑Founder",
                    evidence_ids=[key],
                    linkedin_url=None,
                    linkedin_source=None,
                )
            )
        else:
            add_leader(record, crawl, ref, name, "Co‐Founder")
    result = verify_domain(record, crawl)
    assert sorted(
        (leader.name, leader.role_context) for leader in result.leadership
    ) == [("Avery Gray", "founding"), ("Jordan Singh", "founding")]
    assert not any(check.status == "conflicting" for check in result.claims)


def test_unselected_competing_ceo_blocks_current_role(saved):
    record, crawl, _ = saved
    evidence = ceo(
        "competing",
        "Avery Gray",
        "Avery Gray, Example's CEO, leads the company.",
        path="/company/team",
    )
    crawl.pages.append(page("/company/team", [evidence]))
    result = verify_domain(record, crawl)
    check = checked(result, "leadership")
    assert not result.leadership and result.confidence_breakdown.leadership.score == 0.0
    assert (
        check.status == "conflicting"
        and len({source.source_url for source in check.sources}) == 2
    )
    queue = next(item for item in result.recovery_queue if item.field == "leadership")
    assert queue.root_cause == "unresolved_conflict" and len(queue.evidence_ids) == 2
    assert result.overview.first and result.target_audience and result.emails


def test_explicit_co_ceos_are_compatible(saved):
    record, crawl, _ = saved
    original = crawl.pages[1].evidence[0]
    original.text = "Nia Chen, Example's co-CEO, leads the company."
    record.evidence = [ref for ref in record.evidence if ref.original_id != "employee"]
    record.leadership[0].title = "Co‑CEO"
    add_leader(
        record,
        crawl,
        ceo(
            "co-ceo",
            "Avery Gray",
            "Avery Gray, Example's co-CEO, leads the company.",
            path="/company/team",
        ),
        "Avery Gray",
        "Co-CEO",
    )
    result = verify_domain(record, crawl)
    assert (
        len(result.leadership) == 2
        and result.confidence_breakdown.linkedin.score == 0.5
    )


@pytest.mark.parametrize(
    "role,plural", [("Co-founder", "co-founders"), ("Co-CEO", "co-CEOs")]
)
def test_explicit_shared_role_supports_both_people(saved, role, plural):
    record, crawl, _ = saved
    crawl.pages.pop(1)
    record.leadership = []
    shared = block(
        "shared",
        f"Nia Chen and Avery Gray are the {plural} of Example.",
        path="/company/team",
        headings=["Our leadership"],
    )
    key = add_leader(record, crawl, shared, "Nia Chen", role)
    record.evidence = list(select_evidence(crawl, 10_000).sources.values())
    record.leadership.append(
        ResolvedLeader(
            name="Avery Gray",
            title=role,
            evidence_ids=[key],
            linkedin_url=None,
            linkedin_source=None,
        )
    )
    result = verify_domain(record, crawl)
    assert [leader.name for leader in result.leadership] == ["Nia Chen", "Avery Gray"]
    assert not any(claim.status == "conflicting" for claim in result.claims)


def test_dated_new_ceo_can_supersede_a_previous_ceo(saved):
    record, crawl, _ = saved
    crawl.pages[1].evidence[
        0
    ].text = "As of 2022, Nia Chen, Example's CEO, leads the company."
    record.evidence = [ref for ref in record.evidence if ref.original_id != "employee"]
    add_leader(
        record,
        crawl,
        ceo(
            "new",
            "Avery Gray",
            "As of 2025, Avery Gray, Example's CEO, leads the company.",
            path="/company/team",
        ),
        "Avery Gray",
        "CEO",
    )
    result = verify_domain(record, crawl)
    assert [leader.name for leader in result.leadership] == ["Avery Gray"]
    assert checked(result, "leadership").reason_codes == ["superseded_executive_role"]


@pytest.mark.parametrize(
    "url,code",
    [
        ("https://linkedin.com/company/example/", "not_a_personal_linkedin_profile"),
        ("https://linkedin.com/", "not_a_personal_linkedin_profile"),
        ("https://linkedin.com/in/generated-name/", "unobserved_profile"),
    ],
)
def test_invalid_profiles_leave_role_intact(saved, url, code):
    record, crawl, _ = saved
    record.leadership[0].linkedin_url = url
    result = verify_domain(record, crawl)
    assert (
        result.leadership[0].linkedin_url is None
        and result.confidence_breakdown.linkedin.score == 0.0
    )
    assert checked(result, "leadership.linkedin").reason_codes == [code]


def test_competing_profile_links_are_ambiguous(saved):
    record, crawl, _ = saved
    child = crawl.pages[1].evidence[0]
    child.links.append(
        link(
            BASE + "/team", "https://linkedin.com/in/other-nia/", "Nia Chen", "linkedin"
        )
    )
    result = verify_domain(record, crawl)
    assert result.leadership[0].linkedin_url is None
    check = checked(result, "leadership.linkedin")
    assert check.status == "ambiguous" and check.reason_codes == [
        "competing_personal_profiles"
    ]


def test_score_exact_bounds_and_fractional_profiles():
    assert (
        score_coverage(
            overview_sentences=0,
            audience=False,
            public_email=False,
            leaders=0,
            profiles=0,
        )[0]
        == 0.0
    )
    assert (
        score_coverage(
            overview_sentences=2,
            audience=True,
            public_email=True,
            leaders=1,
            profiles=1,
        )[0]
        == 1.0
    )
    score, parts = score_coverage(
        overview_sentences=2, audience=True, public_email=True, leaders=3, profiles=1
    )
    assert parts.linkedin.score == 1 / 3 and score == 0.8667


def test_zero_for_failed_crawl_and_technical_failure_isolated(saved):
    record, crawl, _ = saved
    bad = record.model_dump(mode="json") | {
        "domain": "broken.example.com",
        "overview": "invalid",
    }
    records = verify_saved(
        [bad, record.model_dump(mode="json")], [crawl.model_dump(mode="json")]
    )
    assert [item.status for item in records] == ["failed", "complete"]
    assert records[0].usage == record.usage and records[0].confidence_score == 0.0
    missing = verify_domain(record, DomainResult(domain=record.domain))
    assert missing.status == "failed" and missing.confidence_score == 0.0
    assert any(item.root_cause == "crawl_failure" for item in missing.recovery_queue)


def test_verify_cli_reads_no_credentials_uses_no_network_and_is_deterministic(
    saved, tmp_path, monkeypatch
):
    record, crawl, _ = saved
    extraction, evidence, output = (
        tmp_path / name for name in ("extract.json", "crawl.json", "verify.json")
    )
    main.write_results(extraction, [record])
    main.write_results(evidence, [crawl])
    originals = extraction.read_bytes(), evidence.read_bytes()
    forbidden = Mock(
        side_effect=AssertionError(
            "Offline verification must not open configuration or connect"
        )
    )
    monkeypatch.setattr(main, "dotenv_values", forbidden)
    monkeypatch.setattr(main, "crawl_domains", forbidden)
    monkeypatch.setattr(extract, "GroqProvider", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    args = [
        "--verify-only",
        "--input",
        str(extraction),
        "--evidence",
        str(evidence),
        "--output",
        str(output),
    ]
    assert main.main(args) == 0
    first = output.read_bytes()
    assert main.main(args) == 0 and output.read_bytes() == first
    assert (extraction.read_bytes(), evidence.read_bytes()) == originals
    assert json.loads(first)["domains"][0]["usage"]["total_tokens"] == 250
    with pytest.raises(SystemExit):
        main.main([*args[:-1], str(evidence)])
    forbidden.assert_not_called()


def test_offline_fixture_stops_real_http_transport():
    with (
        httpx.Client(trust_env=False) as client,
        pytest.raises(AssertionError, match="Offline tests"),
    ):
        client.get("https://api.groq.com/openai/v1/models")

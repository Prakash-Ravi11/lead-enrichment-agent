import ast
import asyncio
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright
from test_verify import saved as saved

from browse import (
    DomainResult,
    _candidate,
    _extractor,
    navigation_decision,
    page_key,
    rank_links,
    snapshot_from_dom,
)
from extract import ExtractionSettings, ResolvedLeader, SupportedTextClaim
from extraction_evidence import audience_parts, select_evidence
from recovery import RecoverySettings, VerificationDraft, rank_discovery, recover_domain
from verify import VerifiedOverview, verify_domain


@pytest.fixture(scope="module")
def tab():
    def render(html):
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(chromium_sandbox=True)
            try:
                page = browser.new_context(offline=True).new_page()
                page.set_content(html)
                return page.evaluate(_extractor(), True)
            finally:
                browser.close()

    return render


LAYOUTS = {
    "card": "<article><h3>{person}</h3><p>CEO</p></article>",
    "paragraph": "<p>{person} serves as CEO of {company}.</p>",
    "table": '<table><tr><th scope="row">{person}</th><td>CEO</td></tr></table>',
    "nested": "<section><div><article><h3>{person}</h3><div><p>CEO</p></div></article></div></section>",
    "biography": "<article><h3>{person}</h3><p>CEO at {company}.</p></article>",
    "announcement": "<h3>Classes are expanding, says {company} CEO {person}</h3><p>Read the remarks from the annual briefing.</p>",
    "metadata": "<article><h3>{person}</h3><p>CEO</p></article>",
    "rendered": '<div id="roster"></div><script>document.querySelector("#roster").innerHTML = "<article><h3>{person}</h3><p>CEO</p></article>"</script>',
}
INDUSTRIES = [
    (
        "software",
        "routing software",
        "routes service requests",
        "maintenance coordinators",
        "field technicians",
        "card",
    ),
    (
        "manufacturing",
        "industrial presses",
        "forms sheet metal parts",
        "fabrication shops",
        "appliance manufacturers",
        "table",
    ),
    (
        "healthcare",
        "hearing assessments",
        "measures hearing thresholds",
        "older adults",
        "school nurses",
        "paragraph",
    ),
    (
        "finance",
        "invoice financing",
        "advances funds on invoices",
        "independent exporters",
        "small wholesalers",
        "nested",
    ),
    (
        "retail",
        "reusable packaging",
        "supplies returnable containers",
        "refill stores",
        "market vendors",
        "biography",
    ),
    (
        "education",
        "reading courses",
        "teaches reading comprehension",
        "adult learners",
        "literacy tutors",
        "announcement",
    ),
    (
        "logistics",
        "refrigerated transport",
        "moves temperature-sensitive cargo",
        "regional grocers",
        "produce cooperatives",
        "metadata",
    ),
    (
        "hospitality",
        "group lodging",
        "provides furnished rooms",
        "tour groups",
        "wedding guests",
        "rendered",
    ),
    (
        "professional services",
        "land surveys",
        "maps property boundaries",
        "property owners",
        "municipal planners",
        "table",
    ),
    (
        "consumer goods",
        "portable lanterns",
        "lights outdoor paths",
        "overnight hikers",
        "camp counselors",
        "card",
    ),
]


def fixture(
    tab, *, company, host, person, product, capability, audiences, layout, variant=0
):
    origin = f"https://{host}"
    slug = person.lower().replace(" ", "-")
    profile = f"https://www.linkedin.com/in/{slug}"
    first = f"{company} offers {product}."
    second = f"{company} {capability}."
    contacts = (
        f'<footer><a href="mailto:office@{host}">Public office</a></footer>'
        if not variant
        else f"<footer>Office email is office@{host}.</footer>"
    )
    heading = [
        "Leadership",
        f"Who leads {company}",
        f"Meet the people behind {company}",
    ][variant % 3]
    offering = f"<section class='offering-{variant}'><h2>What we offer</h2><p>{first}</p><p>{second}</p><p>Our service is designed for {audiences[0]} and {audiences[1]}.</p></section>"
    team = f"<section><h2>{heading}</h2>{LAYOUTS[layout].format(company=company, person=person)}</section>"
    if layout == "metadata":
        team += (
            '<script type="application/ld+json">'
            f'{{"@type":"Person","name":"{person}","sameAs":"{profile}"}}'
            "</script>"
        )
    negatives = (
        "<section><h2>Investors</h2><article><p>Sana Mere Founder of Flint Reach</p></article></section>"
        "<section><h2>Customer testimonials</h2><p>Clara Pike CEO at Downmere</p></section>"
        f"<section><h2>Leadership</h2><p>Gavin Lark Former CEO of {company}.</p><p>Petra Dove CTO at Elsewhere Industries.</p></section>"
    )
    content = team + offering if variant else offering + team
    nav_label = ["Write to us", "Reach the office", "Correspondence"][variant % 3]
    raw = tab(
        f'<head><base href="{origin}/"><title>{company}</title></head>'
        f'<nav><a href="/public-office">{nav_label}</a></nav><main>{content}{negatives}</main>{contacts}'
    )
    snapshot = snapshot_from_dom(raw, origin + "/", origin + "/", company, 200, host)
    assert (
        rank_links(snapshot.discovered_links, set(), set())[0].url
        == origin + "/public-office"
    )
    crawl = DomainResult(domain=host, pages=[snapshot])
    evidence = select_evidence(crawl, 10_000)
    citations = [ref.id for ref in evidence.sources.values() if first in ref.text]
    draft = VerificationDraft(
        domain=host,
        usage={"requested_model": ExtractionSettings().model},
        overview=VerifiedOverview(
            first=SupportedTextClaim(text=first, evidence_ids=citations),
            second=SupportedTextClaim(text=second, evidence_ids=citations),
        ),
    )
    settings = RecoverySettings(max_pages=0, max_requests=0)
    verified, _ = asyncio.run(
        recover_domain(
            verify_domain(draft, crawl),
            draft,
            crawl,
            settings,
            ExtractionSettings(),
            dry_run=True,
        )
    )
    return verified, (first, second), profile


@pytest.mark.parametrize(
    ("industry", "product", "capability", "first", "second", "layout"),
    INDUSTRIES,
    ids=[row[0] for row in INDUSTRIES],
)
def test_cross_industry_structural_retrieval(
    tab, industry, product, capability, first, second, layout
):
    result, overview, profile = fixture(
        tab,
        company="Brindlewick",
        host="brindlewick.com",
        person="Mira Venn",
        product=product,
        capability=capability,
        audiences=(first, second),
        layout=layout,
    )
    assert (result.overview.first.text, result.overview.second.text) == overview
    assert set(audience_parts(result.target_audience.text.lower())) == {first, second}
    assert [(p.name, p.title) for p in result.leadership] == [("Mira Venn", "CEO")]
    assert [e.address for e in result.emails] == ["office@brindlewick.com"]
    assert result.leadership[0].linkedin_url == (
        profile if layout == "metadata" else None
    )


@pytest.mark.parametrize(
    ("variant", "company", "host", "person", "product", "first", "second", "layout"),
    [
        (
            0,
            "Calmerwick",
            "calmerwick.com",
            "Tess Alden",
            "rope systems",
            "harbor crews",
            "climbing instructors",
            "card",
        ),
        (
            1,
            "Moorvale",
            "moorvale.org",
            "Kara Quinn",
            "rescue winches",
            "fire brigades",
            "lift operators",
            "nested",
        ),
        (
            2,
            "Avenmere",
            "avenmere.net",
            "Lina Fern",
            "docking arms",
            "port authorities",
            "dock managers",
            "table",
        ),
    ],
)
def test_identity_and_structure_invariance(
    tab, variant, company, host, person, product, first, second, layout
):
    result, overview, _ = fixture(
        tab,
        company=company,
        host=host,
        person=person,
        product=product,
        capability="maintains certified equipment",
        audiences=(first, second),
        layout=layout,
        variant=variant,
    )
    assert (result.overview.first.text, result.overview.second.text) == overview
    assert set(audience_parts(result.target_audience.text.lower())) == {first, second}
    assert [(p.name, p.title) for p in result.leadership] == [(person, "CEO")]
    assert [e.address for e in result.emails] == [f"office@{host}"]
    assert result.confidence_score == 0.8


def test_partial_audience_and_atomic_overview_keep_only_supported_units(saved):
    record, crawl, ids = saved
    record.evidence = []
    record.target_audience = SupportedTextClaim(
        text="Software developers and commercial pilots",
        evidence_ids=[ids["audience"]],
    )
    record.overview.first.text = (
        "Example provides a cloud platform for routing support calls, "
        "and it guarantees perfect translation in every language."
    )
    result = verify_domain(record, crawl)
    assert result.target_audience.text == "Software developers"
    assert (
        result.overview.first.text
        == "Example provides a cloud platform for routing support calls."
    )
    assert result.overview.second is not None


def test_cross_block_newsroom_requires_current_company_affiliation(saved):
    from test_verify import block, page

    record, crawl, _ = saved
    record.evidence = []
    path = "/newsroom/resources"
    blocks = [
        block(
            "byline",
            "Engineering should be useful. Robin Kerr CEO & Co-founder",
            path=path,
            headings=["Dispatches"],
        ),
        block(
            "headline",
            "A conversation about the new factory.",
            path=path,
            headings=["Example CEO Robin Kerr"],
        ),
        block(
            "external",
            "Nora Ash CEO & Co-founder",
            path=path,
            headings=["Customer testimonials"],
        ),
    ]
    crawl.pages = [page(path, blocks)]
    ids = {
        ref.original_id: ref.id for ref in select_evidence(crawl, 0).sources.values()
    }
    record.leadership = [
        ResolvedLeader(
            name=name,
            title="CEO & Co-founder",
            evidence_ids=[ids[ref]],
            linkedin_url=None,
            linkedin_source=None,
        )
        for name, ref in [("Robin Kerr", "byline"), ("Nora Ash", "external")]
    ]
    result = verify_domain(record, crawl)
    assert [leader.name for leader in result.leadership] == ["Robin Kerr"]
    assert set(result.leadership[0].evidence_ids) == {ids["byline"], ids["headline"]}
    crawl.pages[0].evidence[1].heading_hierarchy = ["Outside CEO Robin Kerr"]
    assert not verify_domain(record, crawl).leadership


def test_press_kit_locale_prioritization_and_rank_trace(saved):
    from test_browse import link

    _, crawl, _ = saved
    press = link("press/media-kit")
    locale = link("de-de/press/media-kit")
    regional = link("de-de/contact?region=north")
    pagination = link("press/media-kit?page=2")
    sensitive = link("contact?token=fictional-secret")
    links = [locale, regional, sensitive, pagination, press]
    crawl.discovered_links = links
    ranked = rank_links(links, set(), set())
    assert ranked.index(press) < ranked.index(locale)
    assert regional in ranked and pagination in ranked
    assert page_key(press.url) != page_key(pagination.url)
    recovery = rank_discovery(crawl, ["leadership", "emails"], [], set())
    assert recovery[0][0] == press.url
    trace = navigation_decision(recovery, links, set())
    assert trace.selected_url == press.url
    assert len(trace.ordered) == trace.eligible_count
    assert "fictional-secret" not in trace.model_dump_json()
    assert [score for _, _, score in trace.ordered] == sorted(
        [score for _, _, score in trace.ordered], reverse=True
    )
    assert _candidate(press)[1] == "press"


def test_production_modules_do_not_import_or_read_benchmark_answers():
    root = Path(__file__).resolve().parents[1]
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("benchmarks"), path.name
            if isinstance(node, ast.Import):
                assert all(
                    not alias.name.startswith("benchmarks") for alias in node.names
                ), path.name
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "reference_labels.json" not in node.value, path.name


def test_prompt_trace_records_exact_selected_and_excluded_ids(saved):
    from extract import extract_domain

    _, crawl, _ = saved
    result = extract_domain(
        crawl, ExtractionSettings(max_evidence_chars=950), dry_run=True
    )
    trace = result.request_evidence[0]
    selected = set(trace["selected_ids"])
    excluded = {key for group in trace["excluded_by_reason"].values() for key in group}
    assert selected == {ref.id for ref in result.evidence}
    assert selected.isdisjoint(excluded)
    assert selected | excluded == set(select_evidence(crawl, 0).sources)

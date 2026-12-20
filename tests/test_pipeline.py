import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import urlsplit

import httpx
import pytest
from test_extract import wire_response
from test_verify import block, ceo, link, page

import groq_provider
import main
import pipeline
from browse import PageFailure
from groq_provider import CHAT_URL, GroqProvider
from pipeline import CompanyRecord, DomainTrace

KEY = "offline-test-secret-never-written"
DESCRIPTION = "Example provides a cloud platform for routing support calls."
FUNCTION = "The platform routes calls to support agents in real time."
AUDIENCE = "Example is built for software developers and enterprise support teams."


def homepage(*, leader=False, paths=(), audience=AUDIENCE):
    blocks = [
        block("description", DESCRIPTION, path="/"),
        block("function", FUNCTION, path="/"),
        block("audience", audience, path="/"),
        block(
            "contact",
            "General inquiries",
            path="/",
            links=[
                link(
                    "https://example.com/",
                    "mailto:hello@example.com",
                    "General inquiries",
                    "mailto",
                )
            ],
        ),
    ]
    if leader:
        blocks.append(founder("/"))
    result = page("/", blocks)
    result.discovered_links.extend(
        link(result.source_url, f"https://example.com{path}", label, "first_party")
        for path, label in paths
    )
    return result


def founder(path):
    return ceo(
        "founder",
        "Nia Chen",
        "Nia Chen, Example's CEO, leads the company.",
        path=path,
        url="https://linkedin.com/in/nia-chen/",
    )


def for_site(snapshot, host):
    if host == "example.com":
        return snapshot.model_copy(deep=True)
    return type(snapshot).model_validate_json(
        snapshot.model_dump_json().replace("example.com", host)
    )


def complete_draft(payload, *, include_audience=True):
    blocks = {ref["text"]: ref["id"] for ref in payload["evidence"]}
    observations = {item["kind"]: item for item in payload["observations"]}
    leadership = []
    if person := blocks.get("Nia Chen, Example's CEO, leads the company."):
        leadership.append(
            {
                "name": "Nia Chen",
                "title": "CEO",
                "evidence_ids": [person],
                "linkedin_id": observations["linkedin"]["id"],
            }
        )
    return {
        "overview": {
            "first": {"text": DESCRIPTION, "evidence_ids": [blocks[DESCRIPTION]]},
            "second": {"text": FUNCTION, "evidence_ids": [blocks[FUNCTION]]},
        },
        "target_audience": {
            "text": "Developers and enterprise support teams",
            "evidence_ids": [blocks[AUDIENCE]],
        }
        if include_audience
        else None,
        "emails": [{"email_id": observations["email"]["id"]}],
        "leadership": leadership,
    }


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in (
        "MAX_PAGES_PER_DOMAIN",
        "MAX_EXTRACTION_ATTEMPTS",
        "RECOVERY_RESERVED_PAGES",
        "RECOVERY_MAX_PAGES",
        "GROQ_MODEL",
        "DOMAIN_DEADLINE_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setenv("GROQ_FREE_PLAN_CONFIRMED", "true")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    time = groq_provider.monotonic()
    monkeypatch.setattr(groq_provider, "monotonic", lambda: time)

    def wait(seconds):
        nonlocal time
        time += seconds

    monkeypatch.setattr(groq_provider, "sleep", wait)
    state = SimpleNamespace(
        pages={}, responses={}, visits=[], requests=[], contexts=[], provider_keys=[]
    )
    browser = SimpleNamespace(close=AsyncMock())
    state.browser = browser

    @asynccontextmanager
    async def playwright():
        yield object()

    @asynccontextmanager
    async def rendered_site(_browser, host, _timeout):
        assert _browser is browser
        try:

            async def read(url):
                state.visits.append(url)
                outcome = state.pages[(host, urlsplit(url).path)]
                if isinstance(outcome, BaseException):
                    raise outcome
                return for_site(outcome, host)

            yield SimpleNamespace(read=read)
        finally:
            state.contexts.append(host)

    def respond(request):
        assert request.url == CHAT_URL
        source = json.loads(request.content)["messages"][-1]["content"]
        payload = json.loads(
            source.removeprefix("<evidence_json>\n").removesuffix("\n</evidence_json>")
        )
        state.requests.append(payload)
        result = next(state.responses[payload["domain"]])(payload)
        return (
            result
            if isinstance(result, httpx.Response)
            else httpx.Response(200, json=result)
        )

    def provider(key, **settings):
        state.provider_keys.append(key)
        return GroqProvider(key, transport=httpx.MockTransport(respond), **settings)

    monkeypatch.setattr(pipeline, "async_playwright", playwright)
    monkeypatch.setattr(pipeline, "launch_browser", AsyncMock(return_value=browser))
    monkeypatch.setattr(pipeline, "open_rendered_site", rendered_site)
    monkeypatch.setattr(pipeline, "GroqProvider", provider)
    return state


def read_run():
    [run] = list(Path("artifacts/benchmark").iterdir())
    traces = [
        DomainTrace.model_validate(json.loads(path.read_text())["domains"][0])
        for path in sorted(run.glob("domain-*.json"))
    ]
    results = [
        CompanyRecord.model_validate(row)
        for row in json.loads(Path("output.json").read_text())["domains"]
    ]
    assert (run / "output.json").read_bytes() == Path("output.json").read_bytes()
    assert all(
        KEY not in path.read_text(encoding="utf-8") for path in run.glob("*.json")
    )
    return results, traces


def test_fresh_cli_preserves_partial_batch_and_does_not_read_history(
    offline, monkeypatch
):
    blog = "/blog/founders"
    offline.pages.update(
        {
            ("example.com", "/"): homepage(paths=[(blog, "Company founders")]),
            ("example.com", blog): page(blog, [founder(blog)]),
            ("example.org", "/"): PageFailure("http", "HTTP 403", status=403),
            ("example.net", "/"): homepage(leader=True),
        }
    )
    offline.responses = {
        "example.com": iter(
            [lambda data: wire_response(complete_draft(data, include_audience=False))]
        ),
        "example.net": iter([lambda data: wire_response(complete_draft(data))]),
    }
    monkeypatch.setattr(
        main,
        "_read_domains",
        Mock(side_effect=AssertionError("historical inputs must not be read")),
    )
    assert (
        main.main(
            [
                "--domains",
                "example.com",
                "example.org",
                "invalid",
                "example.net",
                "--output",
                "output.json",
            ]
        )
        == 1
    )
    records, traces = read_run()
    assert [record.status for record in records] == [
        "completed",
        "blocked",
        "failed",
        "completed",
    ]
    assert [trace.benchmark.initial.confidence_score for trace in traces] == [
        0.4,
        0,
        0,
        1,
    ]
    assert records[0].confidence_score == records[-1].confidence_score == 1
    assert records[0].leadership[0].linkedin_url == "https://linkedin.com/in/nia-chen/"
    assert (
        trace_source(records[0], records[0].leadership[0].linkedin_evidence_id)
        == f"https://example.com{blog}"
    )
    assert traces[0].benchmark.recovery_usage.pages_attempted == 1
    assert (
        traces[0].benchmark.recovery_usage.api_requests
        == traces[-1].benchmark.recovery_usage.pages_attempted
        == 0
    )
    assert [request["domain"] for request in offline.requests] == [
        "example.com",
        "example.net",
    ]
    assert offline.provider_keys == [KEY]
    offline.browser.close.assert_awaited_once()


def trace_source(record, key):
    return next(
        source.source_url for source in record.evidence if source.evidence_id == key
    )


@pytest.mark.parametrize("malformed_initial", [True, False])
def test_shared_page_and_model_limits_are_enforced(offline, malformed_initial):
    paths = [
        ("/about", "About"),
        ("/contact", "Contact"),
        ("/platform", "Platform"),
        ("/pricing", "Pricing"),
        ("/blog/news", "Company news"),
        ("/blog/bio", "Leadership biographies"),
    ]
    audience = "Healthcare organizations with incoming patient support calls are the intended users by design."
    offline.pages[("example.com", "/")] = homepage(paths=paths, audience=audience)
    for path, _ in paths:
        offline.pages[("example.com", path)] = page(
            path,
            [block(path, "Example describes its call routing platform.", path=path)],
        )

    def initial(data):
        return wire_response(complete_draft(data, include_audience=False))

    offline.responses["example.com"] = iter(
        [
            (lambda _: wire_response(text="{}")) if malformed_initial else initial,
            initial
            if malformed_initial
            else (lambda _: wire_response({"target_audience": None})),
        ]
    )
    assert main.main(["--domains", "example.com"]) == 0
    [record], [trace] = read_run()
    assert record.status == "partial" and record.confidence_score == 0.4
    assert record.usage.pages_attempted == len(set(offline.visits)) == 6
    assert record.usage.api_requests == len(offline.requests) == 2
    assert record.usage.total_tokens == 230
    assert trace.initial_crawl.pages_attempted == 4
    assert trace.benchmark.recovery_usage.api_requests == int(not malformed_initial)
    assert (
        trace.benchmark.initial.confidence_score
        == trace.benchmark.final.confidence_score
    )


@pytest.mark.parametrize(
    ("name", "value", "code"),
    [
        ("GROQ_API_KEY", "", "missing_credentials"),
        ("GROQ_FREE_PLAN_CONFIRMED", "false", "free_plan_confirmation"),
        ("LLM_PROVIDER", "other", "unsupported_provider"),
    ],
)
def test_provider_preflight_never_opens_browser_or_sends_requests(
    offline, monkeypatch, name, value, code
):
    monkeypatch.setenv(name, value)
    assert main.main(["--domains", "example.com"]) == 1
    [record], _ = read_run()
    assert record.status == "blocked" and record.usage.api_requests == 0
    assert code in {issue.code for issue in record.issues}
    assert not offline.visits and not offline.requests


def test_rate_limit_and_quota_are_shared_across_stages_and_domains(offline):
    for domain in ("example.com", "example.org", "example.net"):
        offline.pages[(domain, "/")] = homepage(leader=True)
    offline.responses["example.com"] = iter(
        [
            lambda _: httpx.Response(
                429,
                json={"error": {"message": "Rate limited"}},
                headers={"Retry-After": "2"},
            ),
            lambda data: wire_response(complete_draft(data)),
        ]
    )
    offline.responses["example.org"] = iter(
        [lambda _: httpx.Response(429, json={"error": {"message": "daily quota"}})]
    )
    assert main.main(["--domains", "example.com", "example.org", "example.net"]) == 0
    records, traces = read_run()
    assert len(offline.requests) == 3
    assert [record.usage.api_requests for record in records] == [2, 1, 0]
    assert traces[0].benchmark.initial.usage.rate_wait_seconds == 2
    assert records[0].usage.rate_wait_seconds == 2
    assert records[1].overview and records[2].emails
    assert "daily_quota" in {issue.code for issue in records[2].issues}


def test_interruption_keeps_completed_json_and_closes_resources(offline):
    offline.pages[("example.com", "/")] = homepage(leader=True)
    offline.pages[("example.org", "/")] = KeyboardInterrupt()
    offline.responses["example.com"] = iter(
        [lambda data: wire_response(complete_draft(data))]
    )
    assert main.main(["--domains", "example.com", "example.org"]) == 130
    [record], _ = read_run()
    assert record.domain == "example.com" and record.status == "completed"
    assert offline.contexts == ["example.com", "example.org"]
    offline.browser.close.assert_awaited_once()


def test_failed_atomic_replace_leaves_previous_checkpoint(tmp_path, monkeypatch):
    output = tmp_path / "output.json"
    output.write_text('{"domains": []}', encoding="utf-8")
    monkeypatch.setattr(
        Path, "replace", Mock(side_effect=OSError("simulated replace failure"))
    )
    with pytest.raises(OSError, match="simulated replace failure"):
        main.write_results(output, [])
    assert output.read_text(encoding="utf-8") == '{"domains": []}'
    assert list(tmp_path.iterdir()) == [output]


def test_each_run_gets_sanitized_timing_metadata_without_rewriting_prior_runs(offline):
    offline.pages[("example.com", "/")] = homepage(leader=True)

    def response(data):
        wire = wire_response(complete_draft(data))
        wire["usage"].update(prompt_time=0.01, completion_time=0.02)
        return wire

    offline.responses["example.com"] = iter([response, response])
    assert main.main(["--domains", "example.com"]) == 0
    [first] = list(Path("artifacts/benchmark").iterdir())
    held = {f.name: f.read_bytes() for f in first.glob("*.json")}
    assert main.main(["--domains", "example.com"]) == 0
    [second] = set(Path("artifacts/benchmark").iterdir()) - {first}
    assert first.name != second.name and held == {
        f.name: f.read_bytes() for f in first.glob("*.json")
    }
    data = (second / "run.json").read_text()
    run = json.loads(data)
    assert KEY not in data and str(Path.cwd()) not in data
    assert run["run_id"] == second.name and run["status"] == "completed"
    assert run["started_utc"].endswith("+00:00") and run["completed_utc"].endswith(
        "+00:00"
    )
    record = json.loads((second / "benchmark.json").read_text())["domains"][0]
    metrics = record["measurements"]
    assert metrics["duration_seconds"]["navigation"] is None
    assert metrics["provider"]["reported_processing"] == 0.03
    assert (
        metrics["duration_seconds"]["recovery_verification"]
        <= metrics["duration_seconds"]["recovery_inclusive"]
    )
    assert (
        run["totals"]["elapsed_excluding_wait_seconds"]
        == run["totals"]["elapsed_seconds"]
    )


@pytest.mark.parametrize(
    "mode", ["--crawl-only", "--extract-only", "--verify-only", "--recover-only"]
)
def test_cli_output_cannot_replace_private_configuration(
    tmp_path, monkeypatch, capsys, mode
):
    private = tmp_path / "private.env"
    private.write_text(f"GROQ_API_KEY={KEY}", encoding="utf-8")
    monkeypatch.setattr(main, "ROOT_ENV", private)
    with pytest.raises(SystemExit) as error:
        main.main([mode, "--output", str(private)])
    assert error.value.code == 2
    assert private.read_text(encoding="utf-8") == f"GROQ_API_KEY={KEY}"
    assert KEY not in capsys.readouterr().err

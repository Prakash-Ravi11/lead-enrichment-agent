"""Run the fresh pipeline and summarize paired results from the same evidence."""

import re
from collections import Counter
from collections.abc import Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from time import monotonic, perf_counter
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field

from browse import (
    CrawlFailure,
    CrawlSettings,
    DomainResult,
    async_playwright,
    company_origin,
    crawl_domain,
    launch_browser,
    open_rendered_site,
)
from confidence import ConfidenceBreakdown
from extract import (
    ExtractionIssue,
    ExtractionRecord,
    ExtractionSettings,
    SupportedTextClaim,
    extract_domain,
)
from extraction_evidence import StrictModel
from groq_provider import FREE_MODELS, GroqProvider, ProviderFailure
from profile_search import lookup
from recovery import RecoveredDomain, RecoverySettings, RecoveryUsage, recover_domain
from verify import (
    EmailCategory,
    SourceExcerpt,
    VerifiedDomain,
    VerifiedOverview,
    verify_domain,
)

_PROVIDER_BLOCKS = {
    "authentication",
    "client_setup",
    "daily_quota",
    "free_plan_confirmation",
    "missing_credentials",
    "model_unavailable",
    "permission",
    "unsupported_model",
    "unsupported_provider",
}
_ACCESS_FAILURES = {"blocked_destination", "blocked_redirect", "challenge", "robots"}


class PublicEmail(StrictModel):
    address: str
    category: EmailCategory
    evidence_id: str


class PublicLeader(StrictModel):
    name: str
    title: str
    linkedin_url: str | None
    evidence_ids: list[str]
    linkedin_evidence_id: str | None


class IssueSummary(StrictModel):
    field: str
    code: str


class PipelineUsage(RecoveryUsage):
    active_seconds: float


class CompanyRecord(StrictModel):
    domain: str
    status: Literal["completed", "partial", "blocked", "failed"]
    overview: VerifiedOverview | None
    target_audience: SupportedTextClaim | None
    emails: list[PublicEmail]
    leadership: list[PublicLeader]
    confidence_score: float = Field(ge=0, le=1)
    confidence_breakdown: ConfidenceBreakdown
    evidence: list[SourceExcerpt]
    issues: list[IssueSummary]
    usage: PipelineUsage


class StageCoverage(StrictModel):
    confidence_score: float
    missing_fields: list[str]
    leadership_relationships: int
    linkedin_profiles: int
    public_contacts: int
    rejected_candidates: int
    usage: RecoveryUsage


class Benchmark(StrictModel):
    domain: str
    initial: StageCoverage
    final: StageCoverage
    recovery_usage: RecoveryUsage
    recovery_stop: str
    measurements: dict | None = None


class DomainTrace(StrictModel):
    initial_crawl: DomainResult
    initial_extraction: ExtractionRecord
    initial_verification: VerifiedDomain
    recovery_evidence: DomainResult
    recovery: RecoveredDomain
    benchmark: Benchmark
    profile_search: dict | None = None


def _public_record(
    initial_crawl: DomainResult,
    additional: DomainResult,
    verified: RecoveredDomain,
    elapsed: float,
) -> CompanyRecord:
    failures = [*initial_crawl.errors, *additional.errors]
    api_issues = [
        (issue.field, issue.code)
        for issue in verified.issues
        if issue.field in {"api", "evidence"}
    ]
    blocked = any(code in _PROVIDER_BLOCKS for _, code in api_issues) or any(
        failure.kind in _ACCESS_FAILURES or failure.status_code in {401, 403, 429}
        for failure in failures
    )
    if verified.confidence_score == 0:
        status = "blocked" if blocked else "failed"
    else:
        status = "partial" if verified.recovery_queue else "completed"

    supported = [claim for claim in verified.claims if claim.status == "supported"]
    sources = {
        source.evidence_id: source for claim in supported for source in claim.sources
    }
    usage = verified.usage_accounting["combined"].model_dump()
    usage["duration_seconds"] = elapsed
    issues = dict.fromkeys(
        [
            *(
                (item.field, code)
                for item in verified.recovery_queue
                for code in item.reason_codes
            ),
            *api_issues,
            *(
                (
                    "crawl",
                    f"{error.kind}_{error.status_code}"
                    if error.status_code
                    else error.kind,
                )
                for error in failures
            ),
        ]
    )
    if verified.stop_reason in {
        "deadline",
        "daily_quota",
        "rate_wait",
        "token_budget",
        "browser_unavailable",
    }:
        issues[("recovery", verified.stop_reason)] = None
    return CompanyRecord(
        domain=verified.domain,
        status=status,
        overview=verified.overview,
        target_audience=verified.target_audience,
        emails=[
            PublicEmail(
                address=email.address,
                category=email.category,
                evidence_id=email.source.evidence_id or email.source.id,
            )
            for email in verified.emails
        ],
        leadership=[
            PublicLeader(
                name=person.name,
                title=person.title,
                linkedin_url=person.linkedin_url,
                evidence_ids=person.evidence_ids,
                linkedin_evidence_id=person.linkedin_source.evidence_id
                if person.linkedin_source
                else None,
            )
            for person in verified.leadership
        ],
        confidence_score=verified.confidence_score,
        confidence_breakdown=verified.confidence_breakdown,
        evidence=list(sources.values()),
        issues=[IssueSummary(field=field, code=code) for field, code in issues],
        usage=PipelineUsage(
            **usage,
            active_seconds=round(
                max(0.0, elapsed - (usage["rate_wait_seconds"] or 0)), 3
            ),
        ),
    )


def _rejected(record: VerifiedDomain) -> set[tuple[str, str]]:
    return {
        *(
            (item.field, item.value)
            for item in record.claims
            if item.value
            and item.status
            in {"unsupported", "ambiguous", "conflicting", "needs_review"}
        ),
        *((item.field, item.proposed) for item in record.issues if item.proposed),
    }


def _stage(
    record: VerifiedDomain, usage: RecoveryUsage, rejected: int
) -> StageCoverage:
    return StageCoverage(
        confidence_score=record.confidence_score,
        missing_fields=list(
            dict.fromkeys(item.field for item in record.recovery_queue)
        ),
        leadership_relationships=len(record.leadership),
        linkedin_profiles=sum(
            person.linkedin_url is not None for person in record.leadership
        ),
        public_contacts=len(record.emails),
        rejected_candidates=rejected,
        usage=usage,
    )


def _setup_error(code: str, message: str) -> ExtractionIssue:
    return ExtractionIssue(field="api", code=code, message=message)


def _measurements(
    crawl, initial, verified, additional, recovered, initial_verify, provider, before
):
    attempts = [*crawl.attempts, *additional.attempts]
    pages = (crawl, additional)
    counters = provider.budget.telemetry if provider else {}
    delta = {key: round(value - before[key], 6) for key, value in counters.items()}
    if not delta.get("processing_reports"):
        delta["reported_processing"] = None
    selection = initial.selection
    reasons = Counter()
    for check in recovered.claims:
        if check.status in {"unsupported", "ambiguous", "conflicting", "needs_review"}:
            reasons.update(check.reason_codes)
    reasons.update(
        issue.code
        for issue in initial.issues
        if issue.proposed is not None or issue.field == "api"
    )
    reasons.update(
        action.reason
        for action in recovered.actions
        if action.action == "verify_candidate"
        and action.outcome
        in {"unsupported", "ambiguous", "conflicting", "needs_review"}
        and re.fullmatch(r"[a-z_]+(?:, [a-z_]+)*", action.reason)
    )
    return {
        "duration_seconds": {
            **{
                key: round(
                    sum((p.component_seconds or {}).get(key, 0) for p in pages), 6
                )
                if any(key in (p.component_seconds or {}) for p in pages)
                else None
                for key in ("navigation", "dom_readiness", "dom_extraction")
            },
            "initial_verification": round(initial_verify, 6),
            "recovery_verification": round(recovered.verification_seconds, 6),
            "recovery_inclusive": additional.duration_seconds,
        },
        "provider": delta or None,
        "browsing": {
            "successful_retrievals": sum(
                attempt.outcome == "success" for attempt in attempts
            ),
            "failed_pages": len(
                {attempt.url for attempt in attempts if attempt.outcome == "failed"}
                - {attempt.url for attempt in attempts if attempt.outcome == "success"}
            ),
            "duplicate_urls_prevented": len(
                set().union(*(p.duplicate_candidates or set() for p in pages))
            )
            if any(p.duplicate_candidates is not None for p in pages)
            else None,
            "navigation_retries": sum(attempt.attempt > 1 for attempt in attempts),
            "captured_blocks": crawl.evidence_blocks + additional.evidence_blocks,
            "duplicate_content_retrievals": sum(
                p.duplicate_content_retrievals for p in pages
            ),
        },
        "selection": selection.model_dump() if selection else None,
        "model": initial.usage.requested_model
        if initial.usage.requested_model in FREE_MODELS
        else None,
        "inference_retries": sum(
            max(0, recovered.usage_accounting[stage].api_requests - 1)
            for stage in ("historical", "additional")
        ),
        "recovered_fields": sorted(
            {
                item.field
                for item in recovered.field_provenance
                if item.outcome == "supported" and item.previous != item.final
            }
        ),
        "missing_count_before": len(verified.recovery_queue),
        "missing_count_after": len(recovered.recovery_queue),
        "failure_categories": dict(
            Counter(error.kind for p in pages for error in p.errors)
        ),
        "rejection_categories": dict(reasons),
    }


async def enrich_domains(
    domains: list[str],
    crawl_settings: CrawlSettings,
    llm: ExtractionSettings,
    recovery_settings: RecoverySettings,
    *,
    api_key: str,
    confirmed: bool,
    provider_name: str,
    search_key: str = "",
    headed: bool = False,
    persist: Callable[[list[CompanyRecord], DomainTrace], None],
) -> list[CompanyRecord]:
    records: list[CompanyRecord] = []
    initial_crawl = replace(
        crawl_settings,
        max_pages=crawl_settings.max_pages - recovery_settings.fresh_reserved_pages,
    )
    async with AsyncExitStack() as resources:
        browser = None
        provider = None
        blocker = None
        if provider_name.casefold() != "groq":
            blocker = _setup_error(
                "unsupported_provider", "Only GroqCloud Free Plan is supported"
            )
        elif llm.model not in FREE_MODELS:
            blocker = _setup_error(
                "unsupported_model", "Choose an approved Free Plan model"
            )
        else:
            try:
                provider = resources.enter_context(
                    GroqProvider(
                        api_key,
                        confirmed=confirmed,
                        timeout=llm.timeout_seconds,
                        token_limit=llm.token_limit_per_minute,
                        request_limit=llm.request_limit_per_minute,
                    )
                )
            except ProviderFailure as exc:
                blocker = _setup_error(exc.code, str(exc))
        can_browse = provider is not None

        @asynccontextmanager
        async def site_factory(company: str, timeout: int):
            nonlocal browser
            if browser is None:
                playwright = await resources.enter_async_context(async_playwright())
                browser = await launch_browser(playwright, headed=headed)
                resources.push_async_callback(browser.close)
            async with open_rendered_site(browser, company, timeout) as site:
                site.profile_metadata = True
                yield site

        for value in domains:
            start = monotonic()
            measured_provider = provider
            telemetry_before = provider.budget.telemetry.copy() if provider else {}
            deadline = start + crawl_settings.deadline_seconds
            try:
                origin = company_origin(value)
            except (UnicodeError, ValueError):
                name = re.sub(r"[\x00-\x1f\x7f]", "", value)
                name = (
                    re.sub(r"^(?:[^/]+://)?[^/]*@", "", name)
                    .split("?", 1)[0]
                    .split("#", 1)[0]
                )
                crawl = DomainResult(
                    domain=name[:253],
                    stop_reason="invalid_domain",
                    errors=[
                        CrawlFailure(
                            kind="invalid_domain",
                            message="Expected a public company origin",
                        )
                    ],
                )
            else:
                hostname = urlsplit(origin).hostname
                if can_browse:
                    crawl = await crawl_domain(
                        None,
                        origin,
                        initial_crawl,
                        site_factory=site_factory,
                        deadline=deadline,
                    )
                    crawl.domain = hostname
                else:
                    crawl = DomainResult(
                        domain=hostname, stop_reason="provider_configuration"
                    )

            initial = extract_domain(
                crawl,
                llm,
                client=provider if crawl.pages else None,
                setup_issue=blocker,
                deadline=deadline,
            )
            if blocker and crawl.stop_reason == "provider_configuration":
                initial.issues.append(blocker)
            provider_problem = next(
                (issue for issue in initial.issues if issue.code in _PROVIDER_BLOCKS),
                None,
            )
            if provider_problem:
                blocker, provider = provider_problem, None
            verification_started = perf_counter()
            initial_verified = verify_domain(initial, crawl)
            verification_elapsed = perf_counter() - verification_started
            initial_elapsed = round(monotonic() - start, 3)
            recovered, additional = await recover_domain(
                initial_verified,
                initial,
                crawl,
                recovery_settings,
                llm,
                dry_run=False,
                deadline=deadline,
                provider=None
                if any(issue.code == "refusal" for issue in initial.issues)
                else provider,
                site_factory=site_factory if can_browse and crawl.pages else None,
                blocker=blocker.code if blocker else None,
            )
            if recovered.stop_reason in _PROVIDER_BLOCKS and provider:
                blocker = _setup_error(
                    recovered.stop_reason,
                    "Groq inference is unavailable for this batch",
                )
                provider = None
            elapsed = round(monotonic() - start, 6)
            record = _public_record(crawl, additional, recovered, elapsed)
            lookup_start = monotonic()
            search = await lookup(record, search_key, deadline)
            search["seconds"] = round(monotonic() - lookup_start, 4)
            if search_key:
                elapsed = round(monotonic() - start, 6)
                record = _public_record(crawl, additional, recovered, elapsed)
            records.append(record)
            initial_rejections = _rejected(initial_verified)
            final_rejections = (
                initial_rejections
                | _rejected(recovered)
                | {
                    (item.field, item.proposed)
                    for item in recovered.field_provenance
                    if item.outcome
                    in {"unsupported", "ambiguous", "conflicting", "needs_review"}
                }
            )
            usage = recovered.usage_accounting
            persist(
                records,
                DomainTrace(
                    profile_search=search,
                    initial_crawl=crawl,
                    initial_extraction=initial,
                    initial_verification=initial_verified,
                    recovery_evidence=additional,
                    recovery=recovered,
                    benchmark=Benchmark(
                        domain=record.domain,
                        initial=_stage(
                            initial_verified,
                            usage["historical"].model_copy(
                                update={"duration_seconds": initial_elapsed}
                            ),
                            len(initial_rejections),
                        ),
                        final=_stage(recovered, record.usage, len(final_rejections)),
                        recovery_usage=usage["additional"],
                        recovery_stop=recovered.stop_reason,
                        measurements=_measurements(
                            crawl,
                            initial,
                            initial_verified,
                            additional,
                            recovered,
                            verification_elapsed,
                            measured_provider,
                            telemetry_before,
                        ),
                    ),
                ),
            )
    return records

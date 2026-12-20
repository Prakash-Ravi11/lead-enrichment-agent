"""Replay the frozen blind inputs and saved proposals with no browser or model."""

import argparse
import asyncio
import json
from pathlib import Path

from extract import (
    ExtractionIssue,
    ExtractionSettings,
    ResolvedLeader,
    SupportedTextClaim,
)
from pipeline import DomainTrace
from recovery import RecoverySettings, VerificationDraft, _merge_crawl, recover_domain
from verify import VerifiedOverview, verify_domain


def replay(trace):
    crawl = _merge_crawl(trace.initial_crawl, trace.recovery_evidence)
    frozen = trace.recovery
    draft = VerificationDraft(
        domain=frozen.domain,
        usage=trace.initial_extraction.usage,
        overview=frozen.overview,
        target_audience=frozen.target_audience,
        emails=frozen.emails,
        leadership=frozen.leadership,
        evidence=frozen.evidence,
    )
    # Only replay recorded proposals and use their original citations. Each
    # bypasses neither model-output parsing in the historical run nor verification.
    candidates = [
        (p.field, p.proposed, p.evidence_ids)
        for p in frozen.field_provenance
        if p.action == "targeted_extraction" and p.proposed and p.evidence_ids
    ]
    candidates.extend(
        (c.field, c.value, c.evidence_ids)
        for c in trace.initial_verification.claims
        if c.value and c.evidence_ids and c.status != "supported"
    )
    proposed = set()
    for subject, text, ids in candidates:
        identity = (subject, text)
        if identity in proposed:
            continue
        proposed.add(identity)
        if subject == "leadership" and " | " in text:
            name, title = text.split(" | ", 1)
            draft.leadership.append(
                ResolvedLeader(
                    name=name,
                    title=title,
                    evidence_ids=ids,
                    linkedin_url=None,
                    linkedin_source=None,
                )
            )
            continue
        if subject == "target_audience" and draft.target_audience is None:
            draft.target_audience = SupportedTextClaim(text=text, evidence_ids=ids)
            continue
        if subject.startswith("overview."):
            slot = subject.split(".")[-1]
            overview = draft.overview or VerifiedOverview(first=None, second=None)
            if getattr(overview, slot) is None:
                draft.overview = overview.model_copy(
                    update={slot: SupportedTextClaim(text=text, evidence_ids=ids)}
                )
                continue
        draft.issues.append(
            ExtractionIssue(
                field=subject,
                code="historical_proposal",
                message="Archived candidate and original evidence references",
                proposed=text,
                evidence_ids=ids,
            )
        )
    verified = verify_domain(draft, crawl)
    settings = RecoverySettings(max_pages=0, max_requests=0)
    result, additional = asyncio.run(
        recover_domain(
            verified, draft, crawl, settings, ExtractionSettings(), dry_run=True
        )
    )
    assert (
        additional.pages_attempted
        == result.usage_accounting["additional"].api_requests
        == 0
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.trace_directory.glob("domain-*.json"))
    if not paths:
        parser.error("No saved domain traces were found")
    results = []
    for path in paths:
        for row in json.loads(path.read_text(encoding="utf-8"))["domains"]:
            result = replay(DomainTrace.model_validate(row))
            results.append(result.model_dump(mode="json"))
    args.output.write_text(
        json.dumps({"domains": results}, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

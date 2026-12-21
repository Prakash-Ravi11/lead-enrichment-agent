"""Verify saved extractions against the saved first-party crawl without network I/O."""

import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal
from urllib.parse import unquote, urlsplit

from pydantic import Field, ValidationError

from browse import DomainResult
from confidence import ConfidenceBreakdown, score_coverage
from extract import (
    ExtractionIssue,
    ExtractionRecord,
    ResolvedEmail,
    ResolvedLeader,
    SupportedTextClaim,
    UsageStats,
    _clean,
    _customer_intro_supports,
    _internal_team,
    _linked_to_person,
    _one_sentence,
    _ownership,
    _phrase,
    _role_title,
)
from extraction_evidence import (
    EvidenceReference,
    Observation,
    PreparedEvidence,
    StrictModel,
    _addresses,
    _attribution,
    audience_context,
    audience_parts,
    audience_segments,
    describes_use_instead_of_users,
    intended_audiences,
    personal_linkedin,
    select_evidence,
    team_heading,
)

ClaimStatus = Literal[
    "supported", "unsupported", "ambiguous", "conflicting", "missing", "needs_review"
]
EmailCategory = Literal[
    "general",
    "sales",
    "partnerships",
    "support",
    "careers",
    "security",
    "legal",
    "privacy",
    "abuse",
    "events",
    "other",
]


class SourceExcerpt(StrictModel):
    evidence_id: str | None
    source_url: str
    excerpt: str


class ClaimCheck(StrictModel):
    field: str
    value: str | None
    status: ClaimStatus
    reason_codes: list[str]
    evidence_ids: list[str] = Field(default_factory=list)
    sources: list[SourceExcerpt] = Field(default_factory=list)


class VerifiedOverview(StrictModel):
    first: SupportedTextClaim | None
    second: SupportedTextClaim | None


class VerifiedEmail(ResolvedEmail):
    category: EmailCategory
    business_contact: bool


class VerifiedLeader(ResolvedLeader):
    role_context: Literal["founding", "executive", "team"]


class RecoveryEvidence(StrictModel):
    evidence_id: str
    original_id: str
    source_url: str
    heading_hierarchy: list[str]
    excerpt: str
    selection: Literal["selected", "excluded", "unknown"]


class RecoveryItem(StrictModel):
    domain: str
    field: str
    status: ClaimStatus
    root_cause: str
    reason_codes: list[str]
    suggested_action: str
    priority: int
    evidence_ids: list[str] = Field(default_factory=list)
    available_evidence: list[RecoveryEvidence] = Field(default_factory=list)


class VerifiedDomain(StrictModel):
    domain: str
    status: Literal["complete", "partial", "failed"] = "partial"
    overview: VerifiedOverview | None = None
    target_audience: SupportedTextClaim | None = None
    emails: list[VerifiedEmail] = Field(default_factory=list)
    leadership: list[VerifiedLeader] = Field(default_factory=list)
    confidence_score: float = 0.0
    confidence_breakdown: ConfidenceBreakdown
    evidence: list[EvidenceReference] = Field(default_factory=list)
    claims: list[ClaimCheck] = Field(default_factory=list)
    issues: list[ExtractionIssue] = Field(default_factory=list)
    recovery_queue: list[RecoveryItem] = Field(default_factory=list)
    usage: UsageStats | None = None


_STOP = set(
    "a an and are as at be been by can does each every for from has have how in including is it its of on or our per provides provide ready such than that the their them these this to today using use was we were when which who will with world's you your core offers aimed need solution support".split()
)
_ALIAS = {
    "application": "app",
    "applications": "app",
    "development": "develop",
    "developing": "develop",
    "uses": "use",
    "using": "use",
    "built": "build",
    "building": "build",
    "accesses": "access",
    "teams": "team",
    "organisation": "organization",
    "organisations": "organization",
}
_QUALITIES = {
    "modular": r"\bmodular\b|\b(?:components|modules|models|services)\b.{0,90}\bindependently\b",
    "open_source": r"\bopen[- ]source\b|\bbuilt in the open\b",
    "real_time": r"\breal[- ]time\b",
    "automatic": r"\bautomat(?:ic(?:ally)?|ed|ion)\b",
    "free": r"\bfree(?: of charge)?\b|\bno cost\b",
    "guarantee": r"\bguarantee(?:s|d)?\b",
    "sole": r"\b(?:sole|only|exclusive)\b",
}
_NUMBER = re.compile(
    r"(?<![\w.])(?:(?P<direction>sub[- ]?|under\s+|less than\s+|over\s+|more than\s+|at least\s+|up to\s+|[<>]\s*))?"
    r"(?P<currency>[$€£])?(?P<value>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?:\s*(?P<scale>thousand|million|billion|[kmb]))?"
    r"(?:\s*(?P<unit>%|percent|milliseconds?|ms|seconds?|hrs?|hours?|minutes?|days?|years?))?(?!\w|\.\d)",
    re.IGNORECASE,
)
_UNITS = {
    "percent": "%",
    "millisecond": "ms",
    "milliseconds": "ms",
    "seconds": "second",
    "hrs": "hour",
    "hr": "hour",
    "hours": "hour",
    "minutes": "minute",
    "days": "day",
    "years": "year",
}
_RELATIONS = {
    "sub": "lt",
    "under": "lt",
    "less than": "lt",
    "<": "lt",
    "over": "gt",
    "more than": "gt",
    ">": "gt",
    "at least": "ge",
    "up to": "le",
}
_MAGNITUDES = {
    "k": 1000,
    "thousand": 1000,
    "m": 1_000_000,
    "million": 1_000_000,
    "b": 1_000_000_000,
    "billion": 1_000_000_000,
}
_SEGMENTS = {
    "developers": r"\b(?:developers?|builders?|programmers?|software engineers?|developer tools?)\b",
    "enterprise": r"\b(?:enterprises?|large (?:businesses|organizations|organisations))\b",
    "small_business": r"\b(?:small businesses|small business|smbs?|small organizations)\b",
    "startups": r"\b(?:startups?|start-ups?)\b",
    "individuals": r"\b(?:individuals?|solo users?)\b",
    "product_teams": r"\b(?:product teams?|product managers?)\b",
    "healthcare": r"\b(?:healthcare|hospitals?|clinics?)\b",
    "government": r"\b(?:government(?: agencies)?|public sector)\b",
}
_AUDIENCE_SIGNAL = re.compile(
    r"\b(?:built|designed|made|intended|ideal|aimed|geared|tailored|platform|tools|product|solutions?|pricing)\s+(?:\w+\s+){0,2}for\b"
    r"|\bfor (?:developers?|builders?|teams?|enterprises?|individuals?|organizations?|businesses|startups?|engineers?|hospitals?|customers?)\b"
    r"|\b(?:serves|enables|helps|supports)\s+(?:small|large|global|software|support|product|developers?|teams?|businesses|organizations?|enterprise)\b"
    r"|\b(?:developer tools|enterprise (?:account|trial|plan|customers)|from small businesses to global enterprises|use(?:rs)? by design)\b",
    re.I,
)


def _terms(value: str) -> set[str]:
    words = set(re.findall(r"[^\W_]+", _clean(value).casefold())) - _STOP
    return {
        _ALIAS.get(
            word,
            word[:-1]
            if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us"))
            else word,
        )
        for word in words
        if len(word) > 2 and not word.isnumeric()
    }


def _repeated_overview(first: str, second: str) -> bool:
    scale_tail = (
        r"\s+to scale (?:up to )?(?:thousands|millions|billions) of [\w -]+[.!?]?$"
    )
    a, b = (
        _terms(re.sub(scale_tail, "", sentence, flags=re.I))
        for sentence in (first, second)
    )
    shared = len(a & b)
    return shared / max(1, len(a | b)) >= 0.85 or (
        shared >= 3 and shared / min(len(a), len(b)) >= 0.8
    )


def _marketing_statistic(text: str) -> bool:
    return bool(
        re.search(r"\bfortune\s+\d|\b(?:\d+%|world.s (?:top|leading))\b", text, re.I)
    )


def _numbers(value: str):
    value = _clean(value).casefold()
    for match in _NUMBER.finditer(value):
        quantity = Decimal(match["value"].replace(",", "")) * _MAGNITUDES.get(
            match["scale"], 1
        )
        unit = match["unit"] or ""
        direction = (match["direction"] or "").strip(" -")
        # Keep the counted object attached to a lower-bound count (e.g. 50+ stores).
        suffix = value[match.end() :]
        lower_bound = re.match(r"\s*\+", suffix)
        counted = (
            re.match(
                r"\s*(?:built[-‑ ]in\s+)?([a-z][\w-]*)", suffix[lower_bound.end() :]
            )
            if lower_bound
            else None
        )
        yield (
            (
                quantity,
                counted[1] if counted else None,
                match["currency"],
                _UNITS.get(unit, unit),
                _RELATIONS.get(direction, "ge" if lower_bound else "exact"),
            ),
            _terms(value[max(0, match.start() - 40) : match.end() + 55]),
        )


def _numbers_supported(claim: str, sources: list[str]) -> bool:
    observed = [fact for source in sources for fact in _numbers(source)]
    return all(
        any(
            quantity == stored and (not context or bool(context & nearby))
            for stored, nearby in observed
        )
        for quantity, context in _numbers(claim)
    )


def _segments(value: str) -> set[str]:
    return {
        group for group, pattern in _SEGMENTS.items() if re.search(pattern, value, re.I)
    }


def _audience_source(ref: EvidenceReference) -> bool:
    if (
        not ref.text.strip()
        or _internal_team(ref)
        or re.search(r"\bour (?:engineering|recruiting) team\b", ref.text, re.I)
    ):
        return False
    if ref.attribution_context:
        return _customer_intro_supports(ref, ref.text)
    if len(ref.text.split()) < 4 and not list(intended_audiences(ref.text)):
        return False
    return bool(
        audience_context(ref)
        or _AUDIENCE_SIGNAL.search(" ".join([*ref.heading_hierarchy, ref.text]))
    )


_PERFORMANCE_RELATION = re.compile(
    r"\b(?:at machine speed|(?:twice|\d+(?:\.\d+)?x) as (?:fast|accurate)|faster|higher accuracy|guarantees?|ensures?|eliminates?|prevents? all|doubles?|(?:cut|reduc|lower|increas|enhanc|improv)(?:e|es|s|ing)?)\b",
    re.I,
)
_ASPIRATION = re.compile(
    r"\b(?:aims? to|plans? to|hopes? to|intends? to|our goal is to|on (?:our|the) roadmap|not yet)\b",
    re.I,
)
_UNQUALIFIED_SUPERLATIVE = re.compile(
    r"\b(?:world|industry|market)['’]s\s+(?:most trusted|most reliable|best)\b", re.I
)
_ASSISTED_ACTOR = re.compile(
    r"\b(?:helps?|lets?|allows?|enables?)\s+(?:(?:the|your|their|coding|autonomous|software|ai)\s+)*(?P<actor>agents?|teams?|people|developers?|users?)\s+(?:to\s+)?(?P<action>[a-z]+)\b",
    re.I,
)


def _transfers_outcome_between_actors(
    claim: str, refs: list[EvidenceReference]
) -> bool:
    advertised = _ASSISTED_ACTOR.search(claim)
    if advertised is None:
        return False
    observed = {
        relation["actor"].lower().startswith("agent")
        for ref in refs
        for relation in _ASSISTED_ACTOR.finditer(ref.text)
        if relation["action"].casefold() == advertised["action"].casefold()
    }
    return bool(
        observed and advertised["actor"].lower().startswith("agent") not in observed
    )


def _performance_signals(text: str) -> set[str]:
    signals = set()
    for match in _PERFORMANCE_RELATION.finditer(text):
        value = match[0].casefold()
        if value.startswith(("increas", "enhanc", "improv")):
            value = "increase"
        elif value.startswith(("cut", "reduc", "lower")):
            value = "reduce"
        signals.add(value)
    return signals


def _performance_witness(claim: str, ref: EvidenceReference, company: str) -> bool:
    product = rf"(?:{re.escape(company.split('.')[0])}\b|(?:our|the|this) (?:product|platform|software|service|system|tool)\b|we\b)"
    claim_terms = _terms(claim) - _terms(company.split(".")[0])
    required = _performance_signals(claim)
    for clause in re.split(r"[;]|(?<=[.!?])\s+", _clean(ref.text)):
        if (
            required <= _performance_signals(clause)
            and not _ASPIRATION.search(clause)
            and re.search(rf"^\s*{product}", clause, re.I)
            and len(claim_terms & _terms(clause)) / max(1, len(claim_terms)) >= 0.68
        ):
            return True
    return False


def _excerpt(ref: EvidenceReference, keyword: str = "") -> str:
    text = ref.text or ref.context_label or " > ".join(ref.heading_hierarchy)
    if len(text) <= 380:
        return text
    index = text.casefold().find(keyword.casefold()) if keyword else -1
    start = max(0, index - 85)
    return (
        ("…" if start else "")
        + text[start : start + 380]
        + ("…" if len(text) > start + 380 else "")
    )


def _source(ref: EvidenceReference, keyword: str = "") -> SourceExcerpt:
    return SourceExcerpt(
        evidence_id=ref.id, source_url=ref.source_url, excerpt=_excerpt(ref, keyword)
    )


def _check(
    field: str,
    value: str | None,
    status: ClaimStatus,
    codes: list[str],
    ids: list[str] | None = None,
    refs: list[EvidenceReference] | None = None,
    keyword: str = "",
) -> ClaimCheck:
    return ClaimCheck(
        field=field,
        value=value,
        status=status,
        reason_codes=codes,
        evidence_ids=ids or [],
        sources=[_source(ref, keyword) for ref in refs or []],
    )


@dataclass(frozen=True)
class _Corpus:
    crawl: DomainResult
    prepared: PreparedEvidence
    titles: dict[str, str]
    citations: dict[str, EvidenceReference]
    selection_known: bool
    selected_ids: set[str]

    @classmethod
    def build(cls, crawl: DomainResult, record: ExtractionRecord):
        stats = record.selection
        prepared = select_evidence(crawl, stats.selected_characters if stats else 0)
        known = bool(
            stats
            and prepared.stats.selected_characters == stats.selected_characters
            and prepared.stats.selected_blocks == stats.selected_blocks
            and prepared.stats.original_blocks == stats.original_blocks
        )
        explicit = (
            record.request_evidence[-1].get("selected_ids", [])
            if record.request_evidence
            else []
        )
        return cls(
            crawl,
            prepared,
            {page.source_url: page.title for page in crawl.pages},
            {ref.id: ref for ref in record.evidence},
            known or bool(explicit),
            set(explicit) if explicit else set(prepared.selected) if known else set(),
        )

    def resolve(self, ids: list[str]) -> tuple[list[EvidenceReference], str | None]:
        if not ids:
            return [], "missing_reference"
        refs = []
        for key in dict.fromkeys(ids):
            ref = self.prepared.sources.get(key)
            if ref is None:
                return refs, "unknown_or_foreign_reference"
            stored = self.citations.get(key)
            if stored and (
                stored.original_id != ref.original_id
                or stored.source_url != ref.source_url
                or stored.text != ref.text
                or stored.heading_hierarchy != ref.heading_hierarchy
            ):
                return refs, "citation_mismatch"
            refs.append(ref)
        return refs, None

    def text(self, ref: EvidenceReference) -> str:
        return " ".join(
            [self.titles.get(ref.source_url, ""), *ref.heading_hierarchy, ref.text]
        )

    def selection(
        self, ref: EvidenceReference
    ) -> Literal["selected", "excluded", "unknown"]:
        if self.selection_known:
            return "selected" if ref.id in self.selected_ids else "excluded"
        return "unknown"


def _verify_text(field: str, claim: SupportedTextClaim, corpus: _Corpus) -> ClaimCheck:
    refs, error = corpus.resolve(claim.evidence_ids)

    def result(status, codes, witnesses):
        return _check(field, claim.text, status, codes, claim.evidence_ids, witnesses)

    if error:
        return result("unsupported", [error], refs)
    audience = field == "target_audience"
    if (not audience and not _one_sentence(claim.text)) or not _terms(claim.text):
        return result("unsupported", ["not_a_meaningful_sentence"], refs)
    if audience:
        if claim.text.count("(") != claim.text.count(")"):
            return result("needs_review", ["malformed_audience_segment"], refs)
        if describes_use_instead_of_users(claim.text):
            return result("needs_review", ["capability_not_intended_audience"], refs)
        if re.match(
            r"^(?:(?:(?:used|trusted|adopted|chosen) by|serves|has)\s+)?"
            r"(?:(?:more|fewer|less) than |over |about )?\d[\d,.]*"
            r"(?:\s+(?:million|billion|thousand))?\+?\s+",
            claim.text,
            re.I,
        ):
            return result(
                "needs_review", ["adoption_metric_not_intended_audience"], refs
            )
        direct = [ref for ref in refs if _customer_intro_supports(ref, claim.text)]
        eligible = direct + [
            ref for ref in refs if not ref.attribution_context and _audience_source(ref)
        ]
        if not eligible:
            if any(
                _internal_team(ref)
                or re.search(r"\bour engineering team\b", ref.text, re.I)
                for ref in refs
            ):
                return result("unsupported", ["internal_team_context"], refs)
            if any(
                re.search(r"\bpersona\b.*\buse case\b", ref.text, re.I) for ref in refs
            ):
                return result("unsupported", ["customer_story_filter"], refs)
            if any(ref.attribution_context for ref in refs):
                return result("unsupported", ["external_audience_context"], refs)
            return result("needs_review", ["intended_users_not_explicit"], refs)
        if direct:
            return result("supported", ["company_audience_statement"], direct)
        segments = _segments(claim.text)
        present = _segments(
            " ".join(" ".join([*ref.heading_hierarchy, ref.text]) for ref in eligible)
        )
        if segments - present:
            return result("needs_review", ["uncited_audience_segment"], eligible)
    else:
        eligible = [ref for ref in refs if not ref.attribution_context]
        if not eligible:
            return result("unsupported", ["unrelated_company_context"], refs)
        if _UNQUALIFIED_SUPERLATIVE.search(claim.text):
            return result("needs_review", ["unsubstantiated_superlative"], eligible)
        if _transfers_outcome_between_actors(claim.text, eligible):
            return result(
                "needs_review", ["uncorroborated_capability_recipient"], eligible
            )
        named_subject = re.match(
            r"^([A-Z][\w.-]*(?:\s+[A-Z][\w.-]*){0,3})\s+(?:is|provides|offers|develops|builds|operates|makes)\b",
            claim.text,
        )
        if named_subject and named_subject[1].casefold() not in {
            "it",
            "this",
            "we",
            "the",
            "our",
            "they",
        }:
            brand = named_subject[1].casefold()
            domain_name = corpus.prepared.company.split(".")[0]
            titles = [
                corpus.titles.get(ref.source_url, "").casefold() for ref in eligible
            ]
            if (
                brand.removeprefix("www.") != corpus.prepared.company
                and re.sub(r"[^\w]", "", brand) != re.sub(r"[^\w]", "", domain_name)
                and not any(
                    re.search(rf"(?<!\w){re.escape(brand)}(?!\w)", title)
                    for title in titles
                )
            ):
                return result(
                    "needs_review", ["uncorroborated_company_subject"], eligible
                )

    # Use the page title for product identity, but require numeric assertions in the actual cited section.
    if not _numbers_supported(
        claim.text, [" ".join([*ref.heading_hierarchy, ref.text]) for ref in eligible]
    ):
        return result("unsupported", ["uncorroborated_numeric_claim"], eligible)
    raw = " ".join(corpus.text(ref) for ref in eligible)
    if (
        not audience
        and _PERFORMANCE_RELATION.search(claim.text)
        and not any(
            _performance_witness(claim.text, ref, corpus.prepared.company)
            for ref in eligible
        )
    ):
        return result("needs_review", ["uncorroborated_product_outcome"], eligible)
    if (
        not audience
        and not _ASPIRATION.search(claim.text)
        and all(_ASPIRATION.search(ref.text) for ref in eligible)
    ):
        return result("needs_review", ["aspiration_not_established"], eligible)
    if any(
        re.search(pattern, _clean(claim.text), re.I)
        and not re.search(pattern, _clean(raw), re.I)
        for pattern in _QUALITIES.values()
    ):
        return result("needs_review", ["uncited_qualifier"], eligible)
    company_terms = _terms(corpus.prepared.company.split(".")[0])
    terms = _terms(claim.text) - company_terms
    if not audience and len(terms) < 2:
        return result("unsupported", ["not_a_meaningful_sentence"], eligible)
    overlapping = terms & _terms(raw)
    if _clean(claim.text).casefold().rstrip(".?!") in _clean(raw).casefold():
        grounded = True
    elif (
        len(overlapping) >= min(2, len(terms))
        and len(overlapping) / max(1, len(terms)) >= 0.68
    ):
        grounded = True
    else:
        grounded = False
    if not grounded:
        return result("needs_review", ["insufficient_content_overlap"], eligible)
    reason = "grounded_audience" if audience else "grounded_company_description"
    codes = [reason]
    if not audience and _marketing_statistic(claim.text):
        codes.append("company_reported_marketing_statistic")
    if not audience and re.match(r"You can\b", claim.text, re.I):
        codes.append("sales_offering_context")
    return result("supported", codes, eligible)


def _audience_matches(value: str, refs: list[EvidenceReference]):
    def audience_terms(segment):
        return _terms(
            re.sub(r"\bsoftware developers\b", "developers", segment, flags=re.I)
        )

    wanted = audience_terms(value)
    if wanted:
        for ref in refs:
            if _audience_source(ref) and any(
                wanted == audience_terms(segment) for segment in audience_segments(ref)
            ):
                yield ref


def _verify_audience(claim: SupportedTextClaim, corpus: _Corpus) -> ClaimCheck:
    original = _verify_text("target_audience", claim, corpus)
    refs, error = corpus.resolve(claim.evidence_ids)
    if error or "adoption_metric_not_intended_audience" in original.reason_codes:
        return original
    if original.reason_codes == ["company_audience_statement"]:
        return original
    parts = list(intended_audiences(claim.text)) or audience_parts(claim.text)
    if original.status == "supported" and len(parts) < 2:
        return original
    supported = {}
    witnesses = {}
    for part in parts:
        matching = [
            ref for ref in _audience_matches(part, refs) if not ref.attribution_context
        ]
        if matching:
            supported[" ".join(sorted(_terms(part)))] = part
            witnesses.update((ref.id, ref) for ref in matching)
    if not supported:
        if original.status == "supported" and len(parts) > 1:
            original.status = "needs_review"
            original.reason_codes = ["uncorroborated_audience_segments"]
        return original
    if original.status == "supported" and len(supported) == len(parts):
        return original
    value = " and ".join(supported.values())
    return _check(
        "target_audience",
        value[0].upper() + value[1:],
        "supported",
        ["grounded_audience_segments"],
        list(witnesses),
        list(witnesses.values()),
    )


_CLAUSE_START = (
    r"(?:[A-Z][\w.-]*(?:\s+[A-Z][\w.-]*){0,3}|it|they|we)\s+"
    r"(?:is|are|provides|offers|supports|enables|builds|lets|makes|serves|operates|"
    r"delivers|uses|connects|includes|maintains|develops|automates|accepts|tracks|"
    r"guarantees|ensures|eliminates|improves|reduces|prevents)\b"
)
_CLAUSE_BOUNDARY = re.compile(
    rf";\s*|,?\s+and\s+(?={_CLAUSE_START}|(?:it|we|they)\s+\w+)", re.I
)
_PROMOTIONAL_TAIL = re.compile(
    r"\s*(?:,\s*(?:which\b|(?:the\s+)?world['’]s\b|(?:making|reducing|processing|improving)\b)"
    r"|\s+(?:faster|with higher accuracy|at machine speed)\b).*$",
    re.I,
)


def _verify_overview(
    field: str, claim: SupportedTextClaim, corpus: _Corpus
) -> ClaimCheck:
    original = _verify_text(field, claim, corpus)
    if "uncorroborated_product_outcome" in original.reason_codes:
        neutral = re.sub(
            r"\s+faster(?: and|,)?\s+with (?:higher|greater|better) (?:speed|accuracy|precision)[.!]?$",
            ".",
            claim.text,
            flags=re.I,
        )
        if neutral != claim.text:
            reduced = _verify_text(
                field, claim.model_copy(update={"text": neutral}), corpus
            )
            if reduced.status == "supported":
                reduced.reason_codes.append("supported_without_performance_tail")
                return reduced
    refs, error = corpus.resolve(claim.evidence_ids)
    clauses = _CLAUSE_BOUNDARY.split(claim.text.rstrip(".!?"))
    if error or "uncorroborated_company_subject" in original.reason_codes:
        return original
    if original.status == "supported" and len(clauses) == 1:
        return original
    verified = []
    for raw in clauses:
        clause = _PROMOTIONAL_TAIL.sub("", raw).strip()
        if clause == claim.text.rstrip(".!?") or not re.match(
            rf"{_CLAUSE_START}|(?:it|we|they)\s+\w+", clause, re.I
        ):
            continue
        sentence = clause[0].upper() + clause[1:] + "."
        for ref in refs:
            result = _verify_text(
                field, SupportedTextClaim(text=sentence, evidence_ids=[ref.id]), corpus
            )
            if result.status == "supported" and _terms(sentence) <= _terms(
                corpus.text(ref)
            ):
                result.reason_codes.append("supported_independent_clause")
                verified.append(result)
                break
    if original.status == "supported" and len(clauses) == len(verified):
        return original
    if verified:
        return verified[0]
    if original.status == "supported":
        original.status = "needs_review"
        original.reason_codes = ["unverified_compound_claim"]
    return original


_CONTACT_TYPES: tuple[tuple[EmailCategory, str], ...] = (
    ("abuse", r"abuse|trust[- ]and[- ]safety"),
    ("privacy", r"privacy|dpo|gdpr|data[- ]protection"),
    ("security", r"security|vulnerabilit(?:y|ies)"),
    ("legal", r"legal|compliance"),
    ("careers", r"careers?|jobs|recruit(?:ing|ment)"),
    ("events", r"events?|sponsorships?|hackathons?"),
    ("partnerships", r"partnerships?|partners?|alliances?"),
    ("sales", r"sales|business[- ]development|enterprise[- ]sales"),
    ("support", r"support|help|helpdesk|customer[- ]service"),
    ("general", r"info(?:rmation)?|hello|contact|general|inquiries|enquiries|office"),
)


def _address(value: str) -> str | None:
    return next(_addresses(value.strip(), exact=True), None)


def _classify_email(address: str, label: str) -> EmailCategory:
    mailbox = address.split("@", 1)[0].split("+", 1)[0]
    for value in (mailbox, label):
        for category, pattern in _CONTACT_TYPES:
            if re.search(rf"(?<![a-z])(?:{pattern})(?![a-z])", value, re.I):
                return category
    return "other"


def _verify_email(
    email: ResolvedEmail, corpus: _Corpus
) -> tuple[VerifiedEmail | None, ClaimCheck]:
    address = _address(email.address)
    observed = corpus.prepared.observed_in_crawl.get(email.source.id)
    if (
        address is None
        or observed is None
        or observed.kind != "email"
        or address != _address(observed.value)
        or observed.source_url != email.source.source_url
        or observed.link_url != email.source.link_url
    ):
        return None, _check(
            "emails",
            email.address,
            "unsupported",
            ["unobserved_email"],
            [email.source.id],
        )
    category = _classify_email(address, observed.anchor_text)
    verified = VerifiedEmail(
        address=address,
        source=observed,
        category=category,
        business_contact=category in {"general", "sales", "partnerships"},
    )
    witness = corpus.prepared.sources.get(observed.evidence_id or "")
    refs = (
        [_source(witness, address)]
        if witness
        else [
            SourceExcerpt(
                evidence_id=observed.id,
                source_url=observed.source_url,
                excerpt=observed.link_url or observed.anchor_text,
            )
        ]
    )
    return verified, ClaimCheck(
        field="emails",
        value=address,
        status="supported",
        reason_codes=["observed_public_email"],
        evidence_ids=[observed.evidence_id or observed.id],
        sources=refs,
    )


_EXECUTIVE = r"(?:ceo|cto|cfo|coo|cpo|cmo|chief (?:executive|technology|financial|operating|product|marketing) officer)"
_FOUNDER = r"(?:co[- ]?)?founder"
_ROLE_JOIN = r"(?:\s+and\s+|\s*[,/&]\s*)"
_ROLE = re.compile(
    rf"\b(?:{_EXECUTIVE}{_ROLE_JOIN}{_FOUNDER}|{_FOUNDER}{_ROLE_JOIN}{_EXECUTIVE}"
    rf"|co[- ]?(?:chief executive officers?|ceos?|founders?)|{_EXECUTIVE}"
    r"|founder|vice president|managing director|director|engineer)\b",
    re.I,
)
_CEO = re.compile(r"\b(?:co[- ]?)?(?:ceos?|chief executive officers?)\b", re.I)
_PERSON = re.compile(r"(?<![\w-])[A-ZÀ-ÖØ-Þ][\w’'-]+(?:\s+[A-ZÀ-ÖØ-Þ][\w’'-]+){1,4}")
_NON_NAMES = re.compile(
    r"\b(?:our|about|team|leadership|investors|customers|chief|founders?|from|join|this|executive|platform|head|company|meet|director|the|former|previously|retired)\b",
    re.I,
)
_AS_OF = re.compile(
    r"\bas of\s+(?:(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+(?:\d{1,2},?\s+)?)?((?:19|20)\d{2})\b",
    re.I,
)


@dataclass(frozen=True)
class _RoleReport:
    name: str
    title: str
    ref: EvidenceReference
    timeframe: Literal["current", "past", "former"]
    as_of: int | None = None
    corroboration: tuple[EvidenceReference, ...] = ()

    @property
    def evidence_ids(self) -> list[str]:
        return [self.ref.id, *(ref.id for ref in self.corroboration)]


def _role_text(text: str) -> str:
    text = _clean(text)
    text = re.sub(r"\bC\.\s*E\.\s*O\.(?=\W|$)", "CEO", text, flags=re.I)
    return re.sub(r"(?<=\w)\s*&\s*(?=\w)", " and ", text)


def _title_variants(title: str) -> list[str]:
    short = re.sub(r"\bchief executive officer\b", "CEO", title, flags=re.I)
    long = re.sub(r"\bCEO\b", "chief executive officer", title, flags=re.I)
    return list(dict.fromkeys([title, short, long]))


def _shared_role(ref: EvidenceReference, name: str, title: str, company: str) -> bool:
    # A single explicit group statement can document more than one co-founder or co-CEO.
    roles = {
        "cofounder": r"co[- ]?founders",
        "founder": r"founders",
        "coceo": r"co[- ]?(?:CEOs|chief executive officers)",
    }
    role = roles.get(re.sub(r"[- ]", "", title.casefold()))
    company_name = _phrase(company.split(".")[0].replace("-", " "))
    if not role or not company_name:
        return False
    group = rf"(?P<names>{_PERSON.pattern}(?:(?:,\s*(?:and\s+)?|\s+and\s+){_PERSON.pattern}){{1,4}})"
    pattern = (
        group
        + rf"\s+(?i:(?:are|both serve as)\s+(?:the\s+)?{role}\s+(?:of|at)\s+{company_name})(?=$|\s*[,;!?)]|\.(?:\s|$))"
    )
    return any(
        name.casefold()
        in {person[0].casefold() for person in _PERSON.finditer(match["names"])}
        for match in re.finditer(pattern, _role_text(ref.text))
    )


def _timeframe(
    ref: EvidenceReference, name: str, title: str
) -> Literal["current", "past", "former"]:
    if re.fullmatch(r"(?:co[- ]?)?founder", title, re.I):
        return "current"  # Founding is a distinct fact, not a continuing appointment.
    text = _role_text(
        " ".join([ref.context_label, *ref.heading_hierarchy[-1:], ref.text])
    )
    role = "(?:" + "|".join(_phrase(item) for item in _title_variants(title)) + ")"
    person = _phrase(name)
    title_near_person = rf"(?<!\w){person}(?!\w)[^.!?;]{{0,65}}?"
    if (
        re.search(
            title_near_person
            + rf"\b(?:former(?:ly)?|previously|ex[- ]|no longer)\s*[^.!?;]{{0,25}}?\b{role}\b",
            text,
            re.I,
        )
        or re.search(
            rf"\b(?:former|ex[- ])\s*{role}\b[^.!?;]{{0,28}}?\b{person}\b", text, re.I
        )
        or re.search(
            title_near_person + rf"\b{role}\b\s+(?:until\b|from\s+\d{{4}}\s+to\b)",
            text,
            re.I,
        )
        or re.search(
            title_near_person
            + rf"\b(?:stepped down|retired|left)\b[^.!?;]{{0,38}}?\b{role}\b",
            text,
            re.I,
        )
    ):
        return "former"
    if re.search(
        title_near_person
        + rf"\b(?:was|served as|worked as|previously held)\s+(?:the\s+)?{role}\b",
        text,
        re.I,
    ):
        return "past"
    return "current"


def _supports_role(ref: EvidenceReference, name: str, title: str, company: str) -> bool:
    if ref.attribution_context or _timeframe(ref, name, title) != "current":
        return False
    updated = ref.model_copy(
        update={
            "text": re.sub(
                r"\bcurrent\s+(?=(?:co[- ]?)?(?:CEO|chief\s+\w+\s+officer)\b)",
                "",
                _role_text(ref.text),
                flags=re.I,
            )
        }
    )
    return any(
        _ownership(updated, name, variant, company)
        or _shared_role(updated, name, variant, company)
        for variant in _title_variants(title)
    )


def _different_organization(
    ref: EvidenceReference, name: str, title: str, company: str
) -> bool:
    pattern = rf"(?<!\w){_phrase(name)}(?!\w)[^.!?;]{{0,38}}?\b{_phrase(title)}\s+(?:at|of|with)\s+([\w-]+)"
    match = re.search(pattern, _role_text(ref.text), re.I)
    return bool(match and match[1].casefold() != company.split(".")[0].split("-")[0])


def _published_roles(corpus: _Corpus) -> list[_RoleReport]:
    pages = defaultdict(list)
    for ref in corpus.prepared.sources.values():
        pages[ref.source_url].append(ref)
    original_blocks = {
        (page.source_url, block.id): block
        for page in corpus.crawl.pages
        for block in page.evidence
    }
    organization = _phrase(corpus.prepared.company.split(".")[0].replace("-", " "))
    if not organization:
        return []
    editorial_byline = re.compile(rf"\b{organization} Editorial Team\s+[•·]", re.I)
    voice = re.compile(
        rf"^[^\"“”]*?(?i:\b{organization}\b[^.!?\"“”]{{0,140}}\band we\b[^.!?\"“”]{{0,100}}[.!?]\s+(?:As\s+)?our\s+(?P<title>CEO|chief executive officer)\s+)"
        rf"(?P<name>{_PERSON.pattern})(?i:\s+(?:wrote|said|explained|announced)\b)"
    )
    employment = re.compile(
        rf"^I work at {organization}(?=$|[.!?,]|\s+because\b)", re.I
    )
    reports = []
    for refs in pages.values():
        byline = next(
            (
                ref
                for ref in refs
                if not ref.attribution_context and editorial_byline.search(ref.text)
            ),
            None,
        )
        if byline:
            for ref in refs:
                match = voice.match(ref.text)
                if (
                    match
                    and _timeframe(ref, match["name"], match["title"]) == "current"
                ):
                    # The author's introduction can precede a quote in the same DOM block.
                    # Still reject a role framed as a testimonial by the page context.
                    block = original_blocks[(ref.source_url, ref.original_id)]
                    if _attribution(
                        block.model_copy(update={"text": ref.text[: match.end()]})
                    ):
                        continue
                    reports.append(
                        _RoleReport(
                            match["name"],
                            match["title"],
                            ref,
                            "current",
                            corroboration=(byline,),
                        )
                    )
        # A named author must explicitly identify their employer in the article.
        disclosure = next(
            (
                ref
                for ref in refs
                if not ref.attribution_context and employment.match(ref.text)
            ),
            None,
        )
        if not disclosure:
            continue
        bylines = [
            (ref, link)
            for ref in refs
            for link in ref.links
            if not ref.attribution_context
            and link.kind == "first_party"
            and link.url in pages
            and re.fullmatch(
                rf"(?:[^•·]{{1,24}}[•·]\s+\d+\s+(?:minute|min)\s+read\s+)?{_phrase(_role_text(link.text))}",
                _role_text(ref.text),
                re.I,
            )
            and (role := _ROLE.search(_role_text(link.text)))
            and _PERSON.fullmatch(_role_text(link.text)[: role.start()].strip())
            and role.end() == len(_role_text(link.text))
        ]
        if len(bylines) != 1:
            continue
        ref, link = bylines[0]
        label = _role_text(link.text)
        role = _ROLE.search(label)
        name, title = label[: role.start()].strip(), role[0]
        if (
            _NON_NAMES.search(name)
            or not _CEO.search(title)
            and not re.search(r"\b(?:cto|cfo|coo|cpo|cmo|chief|founder)\b", title, re.I)
        ):
            continue
        bio = next(
            (
                bio
                for bio in pages[link.url]
                if not bio.attribution_context
                and bio.heading_hierarchy[-1:] == [name]
                and _role_text(bio.text).casefold()
                in {
                    title.casefold(),
                    _role_text(
                        " ".join([title, *(link.text for link in bio.links)])
                    ).casefold(),
                }
            ),
            None,
        )
        if bio:
            reports.append(
                _RoleReport(
                    name, title, ref, "current", corroboration=(disclosure, bio)
                )
            )
    return reports


def _role_reports(corpus: _Corpus) -> list[_RoleReport]:
    reports = []
    for ref in corpus.prepared.sources.values():
        if ref.attribution_context:
            continue
        for heading in ref.heading_hierarchy:
            role = _ROLE.search(heading)
            if role:
                person = _PERSON.match(heading[role.end() :].strip())
                if (
                    person
                    and not _NON_NAMES.search(person[0])
                    and _supports_role(ref, person[0], role[0], corpus.prepared.company)
                ):
                    reports.append(_RoleReport(person[0], role[0], ref, "current"))
        labels = [
            label
            for label in (ref.context_label, *ref.heading_hierarchy[-1:])
            if _PERSON.fullmatch(label) and not _NON_NAMES.search(label)
        ]
        text = _role_text(ref.text)
        for role in _ROLE.finditer(text):
            title = role[0]
            window = text[max(0, role.start() - 95) : role.start()]
            leading = [
                match[0]
                for match in _PERSON.finditer(window)
                if not _NON_NAMES.search(match[0])
            ]
            for name in dict.fromkeys([*labels, *reversed(leading)]):
                timing = _timeframe(ref, name, title)
                explicit_team = team_heading(ref.heading_hierarchy)
                company_bound = bool(
                    re.search(
                        rf"\b{re.escape(corpus.prepared.company.split('.')[0])}\b",
                        window + text[role.end() : role.end() + 45],
                        re.I,
                    )
                )
                if _supports_role(ref, name, title, corpus.prepared.company) or (
                    timing == "former" and (company_bound or explicit_team)
                ):
                    surrounding = text[max(0, role.start() - 90) : role.end() + 90]
                    dated = _AS_OF.search(surrounding)
                    reports.append(
                        _RoleReport(
                            name, title, ref, timing, int(dated[1]) if dated else None
                        )
                    )
                    break
    return [*reports, *_published_roles(corpus)]


def _ceo_conflict(
    name: str, title: str, own: list[EvidenceReference], reports: list[_RoleReport]
) -> tuple[str | None, list[EvidenceReference]]:
    if not _CEO.search(title):
        return None, []
    contenders = [report for report in reports if _CEO.search(report.title)]
    own_ids = {item.id for item in own}
    dated = [
        report.as_of
        for report in contenders
        if _clean(report.name).casefold() == name.casefold()
        and report.ref.id in own_ids
        and report.as_of is not None
    ]
    competing = []
    has_later = False
    for report in contenders:
        similar_name = _clean(report.name).casefold() == name.casefold()
        if similar_name and report.timeframe != "former":
            continue
        if not similar_name and report.timeframe != "current":
            continue
        if (
            not similar_name
            and re.search(r"\bco[- ]", title, re.I)
            and re.search(r"\bco[- ]", report.title, re.I)
        ):
            continue
        if dated and report.as_of is not None and report.as_of != max(dated):
            if report.as_of > max(dated):
                has_later = True
                competing.append(report.ref)
            continue
        competing.append(report.ref)
    if not competing:
        return None, []
    return (
        "superseded_executive_role"
        if has_later
        else "incompatible_current_executive_evidence"
    ), competing


def _verify_leader(leader: ResolvedLeader, corpus: _Corpus, reports: list[_RoleReport]):
    company = corpus.prepared.company
    name = _role_text(leader.name)
    title = _role_title(_role_text(leader.title), company).strip(" ,;")
    value = f"{name} | {title}"
    refs, error = corpus.resolve(leader.evidence_ids)

    def check(status, codes, witnesses):
        return _check(
            "leadership", value, status, codes, leader.evidence_ids, witnesses, name
        )

    if error:
        return None, check("unsupported", [error], refs)
    supporting = [
        ref
        for ref in refs
        if name and title and _supports_role(ref, name, title, corpus.prepared.company)
    ]
    if not supporting:
        cited = {ref.id for ref in refs}
        titles = {variant.casefold() for variant in _title_variants(title)}
        for report in reports:
            if (
                report.corroboration
                and report.name.casefold() == name.casefold()
                and report.title.casefold() in titles
                and set(report.evidence_ids) <= cited
            ):
                supporting = [report.ref, *report.corroboration]
                break
    if not supporting:
        supporting = _affiliated_byline(name, title, refs, reports)
    if not supporting:
        if all(ref.attribution_context for ref in refs):
            return None, check("unsupported", ["external_attribution"], refs)
        if any(_timeframe(ref, name, title) != "current" for ref in refs):
            return None, check("unsupported", ["historical_role"], refs)
        if any(
            _different_organization(ref, name, title, corpus.prepared.company)
            for ref in refs
        ):
            return None, check("unsupported", ["different_organization"], refs)
        return None, check("unsupported", ["no_person_role_company_link"], refs)
    conflict, competing = _ceo_conflict(name, title, supporting, reports)
    if conflict:
        witnesses = list({ref.id: ref for ref in [*supporting, *competing]}.values())
        status = (
            "unsupported" if conflict == "superseded_executive_role" else "conflicting"
        )
        return None, _check(
            "leadership",
            value,
            status,
            [conflict],
            [ref.id for ref in witnesses],
            witnesses,
            name,
        )
    role_context = (
        "executive"
        if re.search(r"\b(?:ceo|cto|coo|cfo|chief|president)\b", title, re.I)
        else (
            "founding" if re.search(r"\b(?:co[- ]?)?founder\b", title, re.I) else "team"
        )
    )
    verified = VerifiedLeader(
        name=name,
        title=title,
        evidence_ids=[ref.id for ref in supporting],
        linkedin_url=None,
        linkedin_source=None,
        role_context=role_context,
    )
    return verified, _check(
        "leadership",
        value,
        "supported",
        ["person_role_company_link"],
        verified.evidence_ids,
        supporting,
        name,
    )


def _affiliated_byline(name, title, refs, reports):
    # A signed quotation can omit the company. Require the exact full name and
    # compound byline plus an independently attributed executive title nearby.
    if not re.fullmatch(
        rf"(?:{_EXECUTIVE}{_ROLE_JOIN}{_FOUNDER}|{_FOUNDER}{_ROLE_JOIN}{_EXECUTIVE})",
        title,
        re.I,
    ):
        return []
    executive = re.search(_EXECUTIVE, title, re.I)[0]
    variants = {variant.casefold() for variant in _title_variants(executive)}
    byline = rf"(?<![\w-]){_phrase(name)}\s+{_phrase(title)}[.!]?$"
    for ref in refs:
        if (
            ref.attribution_context
            or _timeframe(ref, name, executive) != "current"
            or not re.search(byline, _role_text(ref.text), re.I)
        ):
            continue
        for report in reports:
            if (
                report.ref.source_url == ref.source_url
                and report.ref.id != ref.id
                and report.name.casefold() == name.casefold()
                and report.title.casefold() in variants
                and report.timeframe == "current"
            ):
                return list(
                    {w.id: w for w in (ref, report.ref, *report.corroboration)}.values()
                )
    return []


def _profile_witness(
    observed: Observation, name: str, role_ids: list[str], corpus: _Corpus
) -> EvidenceReference | None:
    if observed.kind != "linkedin" or not personal_linkedin(observed.value):
        return None
    witness = corpus.prepared.sources.get(observed.evidence_id or "")
    if witness is None or witness.attribution_context:
        return None
    exact_name = any(
        _clean(label).casefold() == name.casefold()
        for label in [witness.context_label, *witness.heading_hierarchy[-1:]]
    )
    anchor = observed.anchor_text
    fully_named = re.search(rf"(?<!\w){_phrase(name)}(?!\w)", anchor, re.I)
    if _linked_to_person(observed, name, role_ids) and (
        fully_named or (exact_name and witness.context_kind == "card")
    ):
        return witness
    if not exact_name or witness.context_kind not in {"card", "section"}:
        return None
    # A separate named biography can tie the observed link to the verified person.
    # Require the named anchor and a matching name slug in that single-profile block.
    slug = unquote(urlsplit(observed.value).path.rstrip("/").rsplit("/", 1)[-1])
    anchor_names_owner = re.search(
        rf"(?<!\w){re.escape(name.split()[0])}(?!\w)", anchor, re.I
    )
    same_biography = any(
        ref.source_url == witness.source_url
        and ref.heading_hierarchy == witness.heading_hierarchy
        and not ref.attribution_context
        for role_id in role_ids
        if (ref := corpus.prepared.sources.get(role_id))
    )
    links = {link.url for link in witness.links if personal_linkedin(link.url)}
    if (
        (
            anchor_names_owner
            or (
                same_biography
                and re.fullmatch(
                    r"(?:(?:view\s+)?(?:personal\s+)?linkedin(?:\s+profile)?)?",
                    anchor.strip(),
                    re.I,
                )
            )
        )
        and links == {observed.link_url}
        and slug.casefold().replace("-", "")
        == "".join(re.findall(r"\w+", name.casefold()))
    ):
        return witness
    return None


def _verify_profile(
    proposed: ResolvedLeader, leader: VerifiedLeader, corpus: _Corpus
) -> ClaimCheck:
    source = proposed.linkedin_source
    value = proposed.linkedin_url or (source.value if source else None)
    refs = [corpus.prepared.sources[key] for key in leader.evidence_ids]
    if value is None:
        return _check(
            "leadership.linkedin",
            None,
            "missing",
            ["no_personal_profile"],
            leader.evidence_ids,
            refs,
            leader.name,
        )
    observed = corpus.prepared.observed_in_crawl.get(source.id) if source else None
    if not personal_linkedin(value):
        return _check(
            "leadership.linkedin",
            value,
            "unsupported",
            ["not_a_personal_linkedin_profile"],
            leader.evidence_ids,
            refs,
        )
    if (
        observed is None
        or observed.kind != "linkedin"
        or observed.value != value
        or observed != source
    ):
        return _check(
            "leadership.linkedin",
            value,
            "unsupported",
            ["unobserved_profile"],
            leader.evidence_ids,
            refs,
        )
    witness = _profile_witness(observed, leader.name, leader.evidence_ids, corpus)
    if witness is None:
        return _check(
            "leadership.linkedin",
            value,
            "ambiguous",
            ["ambiguous_person_profile_link"],
            leader.evidence_ids,
            refs,
        )
    matching = {
        unquote(urlsplit(item.value).path).rstrip("/").casefold()
        for item in corpus.prepared.observed_in_crawl.values()
        if _linked_to_person(item, leader.name, leader.evidence_ids)
        or _profile_witness(item, leader.name, leader.evidence_ids, corpus)
    }
    if len(matching) > 1:
        return _check(
            "leadership.linkedin",
            value,
            "ambiguous",
            ["competing_personal_profiles"],
            leader.evidence_ids,
            refs,
            leader.name,
        )
    leader.linkedin_url, leader.linkedin_source = observed.value, observed
    return _check(
        "leadership.linkedin",
        value,
        "supported",
        ["observed_personal_profile"],
        [witness.id],
        [witness],
        leader.name,
    )


_RECOVERY = {
    "overview": (
        1,
        "Reprocess product or business-purpose passages for the incomplete overview.",
    ),
    "target_audience": (
        2,
        "Reprocess product positioning or pricing passages that explicitly identify the intended users or buyers.",
    ),
    "leadership": (
        3,
        "Find first-party leadership biographies that name a person, role, organization, and current status.",
    ),
    "emails": (4, "Review public company contact evidence for observed addresses."),
    "leadership.linkedin": (
        5,
        "Corroborate an observed personal profile in a first-party biography for each accepted leader.",
    ),
}


def _recovery_evidence(
    field: str,
    checks: list[ClaimCheck],
    corpus: _Corpus,
    reports: list[_RoleReport],
    leaders: list[VerifiedLeader],
) -> list[RecoveryEvidence]:
    anchor_text = " ".join(check.value or "" for check in checks)
    terms = _terms(anchor_text)
    cited = {source.evidence_id for check in checks for source in check.sources}
    cited_segments = _segments(
        " ".join(
            corpus.prepared.sources[key].text
            for key in sorted(cited - {None})
            if key in corpus.prepared.sources
        )
    )
    missing_segments = _segments(anchor_text) - cited_segments
    role_ids = {report.ref.id for report in reports if report.timeframe == "current"}
    email_ids = {
        item.evidence_id
        for item in corpus.prepared.observed_in_crawl.values()
        if item.kind == "email"
    }
    profile_ids = {
        item.evidence_id
        for item in corpus.prepared.observed_in_crawl.values()
        if item.kind == "linkedin"
        and any(
            not leader.linkedin_url
            and _linked_to_person(item, leader.name, leader.evidence_ids)
            for leader in leaders
        )
    }
    candidates = []
    for ref in corpus.prepared.sources.values():
        text = corpus.text(ref)
        score = 0
        if field == "target_audience" and _audience_source(ref):
            groups = _segments(" ".join([*ref.heading_hierarchy, ref.text]))
            score = (
                4
                + 8 * len(groups & missing_segments)
                + 2 * len(groups)
                + min(5, len(_terms(text) & terms))
                + 4 * (len(ref.text) <= 380)
                + 3
                * bool(
                    re.search(
                        r"/(?:company|about)(?:/|$)",
                        urlsplit(ref.source_url).path,
                        re.I,
                    )
                )
            )
        elif (
            field == "overview"
            and not ref.attribution_context
            and not _internal_team(ref)
        ):
            qualities = sum(
                bool(
                    re.search(pattern, anchor_text, re.I)
                    and re.search(pattern, ref.text, re.I)
                )
                for pattern in _QUALITIES.values()
            )
            overlap = len(_terms(text) & terms)
            if qualities or overlap >= 3:
                score = 10 * qualities + overlap
            elif (
                not terms
                and len(ref.text) >= 40
                and re.search(
                    r"\b(?:platform|products?|software|services?|tools?|database)\b",
                    text,
                    re.I,
                )
                and re.search(
                    r"\b(?:offers?|provides?|builds?|delivers?|develops?|is an?)\b",
                    ref.text,
                    re.I,
                )
            ):
                score = 5 + 3 * bool(
                    re.search(r"\babout\b", " ".join(ref.heading_hierarchy), re.I)
                )
        elif field == "leadership" and ref.id in role_ids:
            score = 8
        elif field == "emails" and ref.id in email_ids:
            score = 8
        elif field == "leadership.linkedin" and ref.id in profile_ids:
            score = 8
        if score:
            candidates.append((score, ref))
    ranked = sorted(candidates, key=lambda item: (-item[0], item[1].id))
    chosen = []
    seen_content = set()
    for _, ref in ranked:
        identity = _clean(ref.text).casefold()
        if identity in seen_content:
            continue
        seen_content.add(identity)
        chosen.append(ref)
        if len(chosen) == 3:
            break
    return [
        RecoveryEvidence(
            evidence_id=ref.id,
            original_id=ref.original_id,
            source_url=ref.source_url,
            heading_hierarchy=ref.heading_hierarchy,
            excerpt=_excerpt(ref),
            selection=corpus.selection(ref),
        )
        for ref in chosen
    ]


def _recovery_items(
    out: VerifiedDomain, corpus: _Corpus, reports: list[_RoleReport]
) -> list[RecoveryItem]:
    queue = []
    for field, (priority, action) in _RECOVERY.items():
        checks = [
            check
            for check in out.claims
            if check.field == field or check.field.startswith(field + ".")
        ]
        failed = [check for check in checks if check.status != "supported"]
        if field == "leadership":
            failed = [check for check in failed if check.field == "leadership"]
            if out.leadership:
                failed = [check for check in failed if check.status != "missing"]
        if field == "emails" and out.emails:
            failed = [check for check in failed if check.status != "missing"]
        if not failed:
            continue
        status = next(
            state
            for state in (
                "conflicting",
                "unsupported",
                "ambiguous",
                "needs_review",
                "missing",
            )
            if any(check.status == state for check in failed)
        )
        examples = _recovery_evidence(field, failed, corpus, reports, out.leadership)
        ids = list(
            dict.fromkeys(
                key
                for check in failed
                for key in [
                    *check.evidence_ids,
                    *(
                        source.evidence_id
                        for source in check.sources
                        if source.evidence_id
                    ),
                ]
            )
        )
        codes = list(
            dict.fromkeys(code for check in failed for code in check.reason_codes)
        )
        if status == "conflicting":
            cause = "unresolved_conflict"
            action = "Compare competing statements and their explicit dates before accepting a current role."
        elif not corpus.crawl.pages:
            cause = (
                "crawl_failure"
                if corpus.crawl.status == "failed" or corpus.crawl.errors
                else "no_saved_evidence"
            )
        elif field == "leadership.linkedin" and not out.leadership:
            cause = "leadership_prerequisite"
            action = "Establish a supported person-role relationship before checking for a personal profile."
        elif any(item.selection == "selected" for item in examples) and not (
            "uncited_audience_segment" in codes
            and any(item.selection == "excluded" for item in examples)
        ):
            cause = (
                "selected_evidence_not_extracted"
                if status == "missing"
                else "selected_evidence_cited_incorrectly"
            )
        elif any(item.selection == "excluded" for item in examples):
            cause = "evidence_excluded_during_preprocessing"
        elif examples:
            cause = "evidence_present_selection_unknown"
        elif status != "missing":
            cause = "rejected_during_validation"
        else:
            cause = "absent_from_saved_crawl"
        queue.append(
            RecoveryItem(
                domain=out.domain,
                field=field,
                status=status,
                root_cause=cause,
                reason_codes=codes,
                suggested_action=action,
                priority=priority,
                evidence_ids=list(
                    dict.fromkeys([*ids, *(item.evidence_id for item in examples)])
                ),
                available_evidence=examples,
            )
        )
    return queue


def _new_result(domain: str, usage: UsageStats | None) -> VerifiedDomain:
    _, breakdown = score_coverage(
        overview_sentences=0, audience=False, public_email=False, leaders=0, profiles=0
    )
    return VerifiedDomain(domain=domain, usage=usage, confidence_breakdown=breakdown)


def _failed(domain: str, usage: UsageStats | None, code: str) -> VerifiedDomain:
    out = _new_result(domain, usage)
    out.status = "failed"
    out.issues.append(
        ExtractionIssue(
            field="input",
            code=code,
            message="The saved artifacts could not support verification for this domain",
        )
    )
    for field, (priority, action) in _RECOVERY.items():
        out.claims.append(_check(field, None, "missing", [code]))
        out.recovery_queue.append(
            RecoveryItem(
                domain=domain,
                field=field,
                status="missing",
                root_cause=code,
                reason_codes=[code],
                suggested_action=action,
                priority=priority,
            )
        )
    return out


def verify_domain(record: ExtractionRecord, crawl: DomainResult) -> VerifiedDomain:
    if record.domain.casefold() != crawl.domain.casefold():
        return _failed(record.domain, record.usage, "crawl_domain_mismatch")
    corpus = _Corpus.build(crawl, record)
    out = _new_result(record.domain, record.usage)
    out.issues.extend(record.issues)
    accepted_refs = {}
    reports = _role_reports(corpus)

    def retain(ids: list[str]) -> None:
        for key in ids:
            if key in corpus.prepared.sources:
                accepted_refs[key] = corpus.prepared.sources[key]

    def historical_or_missing(field: str, fallback: str) -> ClaimCheck:
        issue = next(
            (
                item
                for item in reversed(record.issues)
                if item.field == field and item.proposed
            ),
            None,
        )
        if issue is None:
            return _check(field, None, "missing", [fallback])
        # Re-evaluate prior rejected text for diagnostics only. Nothing is promoted during verification.
        note = _verify_text(
            field,
            SupportedTextClaim(text=issue.proposed, evidence_ids=issue.evidence_ids),
            corpus,
        )
        if note.status == "supported":
            note.status = "needs_review"
        note.reason_codes.insert(0, f"extraction_{issue.code}")
        return note

    def text_field(
        field: str, claim: SupportedTextClaim | None
    ) -> SupportedTextClaim | None:
        if claim is None:
            check = historical_or_missing(field, "no_extracted_claim")
        elif field == "target_audience":
            check = _verify_audience(claim, corpus)
        else:
            check = _verify_overview(field, claim, corpus)
        out.claims.append(check)
        if claim is None or check.status != "supported" or check.value is None:
            return None
        ids = [source.evidence_id for source in check.sources if source.evidence_id]
        return SupportedTextClaim(text=check.value, evidence_ids=ids)

    first = text_field(
        "overview.first", record.overview.first if record.overview else None
    )
    second = text_field(
        "overview.second", record.overview.second if record.overview else None
    )
    if first and second and _repeated_overview(first.text, second.text):
        out.claims[-1].status = "unsupported"
        out.claims[-1].reason_codes = ["repetitive_overview_sentence"]
        second = None
    if first or second:
        out.overview = VerifiedOverview(first=first, second=second)
    out.target_audience = text_field("target_audience", record.target_audience)
    for claim in (first, second, out.target_audience):
        if claim:
            retain(claim.evidence_ids)

    addresses = set()
    for email in record.emails:
        value, check = _verify_email(email, corpus)
        if value and value.address in addresses:
            continue
        out.claims.append(check)
        if value:
            addresses.add(value.address)
            out.emails.append(value)
            retain(check.evidence_ids)
    if not record.emails:
        out.claims.append(
            _check("emails", None, "missing", ["no_extracted_public_email"])
        )

    # Include independently supported cited roles when comparing leaders, even if a prose scan misses a name.
    for candidate in record.leadership:
        refs, error = corpus.resolve(candidate.evidence_ids)
        if error or not _CEO.search(candidate.title):
            continue
        name, title = _role_text(candidate.name), _role_text(candidate.title)
        for ref in refs:
            if _supports_role(ref, name, title, corpus.prepared.company) and not any(
                report.ref.id == ref.id
                and report.name.casefold() == name.casefold()
                and _CEO.search(report.title)
                for report in reports
            ):
                reports.append(_RoleReport(name, title, ref, "current"))
    people = set()
    for leader in record.leadership:
        value, check = _verify_leader(leader, corpus, reports)
        if value:
            identity = (
                value.name.casefold(),
                _title_variants(value.title)[-1].casefold(),
            )
            if identity in people:
                continue
            people.add(identity)
        out.claims.append(check)
        if value:
            out.leadership.append(value)
            retain(value.evidence_ids)
            profile = _verify_profile(leader, value, corpus)
            out.claims.append(profile)
            if profile.status == "supported":
                retain(profile.evidence_ids)
        elif leader.linkedin_url:
            out.claims.append(
                _check(
                    "leadership.linkedin",
                    leader.linkedin_url,
                    "unsupported",
                    ["leadership_prerequisite"],
                    leader.evidence_ids,
                )
            )
    if not record.leadership:
        ceos = [
            report
            for report in reports
            if report.timeframe == "current" and _CEO.search(report.title)
        ]
        competing = next(
            (
                (report, witnesses)
                for report in ceos
                for code, witnesses in [
                    _ceo_conflict(report.name, report.title, [report.ref], reports)
                ]
                if code == "incompatible_current_executive_evidence"
            ),
            None,
        )
        if competing:
            report, witnesses = competing
            conflicting = list(
                {ref.id: ref for ref in [report.ref, *witnesses]}.values()
            )
            out.claims.append(
                _check(
                    "leadership",
                    None,
                    "conflicting",
                    ["incompatible_current_executive_evidence"],
                    [ref.id for ref in conflicting],
                    conflicting,
                )
            )
        else:
            out.claims.append(
                _check("leadership", None, "missing", ["no_extracted_leadership"])
            )
    if not out.leadership and not any(
        check.field == "leadership.linkedin" for check in out.claims
    ):
        out.claims.append(
            _check("leadership.linkedin", None, "missing", ["leadership_prerequisite"])
        )

    leaders = {leader.name.casefold() for leader in out.leadership}
    profiles = {
        leader.name.casefold() for leader in out.leadership if leader.linkedin_url
    }
    out.confidence_score, out.confidence_breakdown = score_coverage(
        overview_sentences=int(first is not None) + int(second is not None),
        audience=out.target_audience is not None,
        public_email=bool(out.emails),
        leaders=len(leaders),
        profiles=len(profiles),
    )
    out.evidence = list(accepted_refs.values())
    out.recovery_queue = _recovery_items(out, corpus, reports)
    out.status = (
        "failed"
        if not crawl.pages
        else ("partial" if out.recovery_queue else "complete")
    )
    return out


def verify_saved(
    entries: list[dict], crawl_entries: list[dict], domains: list[str] | None = None
) -> list[VerifiedDomain]:
    named = {item["domain"].casefold(): item for item in crawl_entries}
    requested = {domain.casefold() for domain in domains or []}
    results = []
    for entry in entries:
        domain = entry["domain"]
        key = domain.casefold()
        if requested and key not in requested:
            continue
        try:
            record = ExtractionRecord.model_validate(entry)
        except ValidationError:
            try:
                usage = UsageStats.model_validate(entry.get("usage"))
            except ValidationError:
                usage = None
            results.append(_failed(domain, usage, "invalid_extraction_record"))
            continue
        if key not in named:
            results.append(_failed(domain, record.usage, "crawl_record_missing"))
            continue
        try:
            crawl = DomainResult.model_validate(named[key])
        except ValidationError:
            results.append(_failed(domain, record.usage, "invalid_crawl_record"))
            continue
        results.append(verify_domain(record, crawl))
    if domains:
        verified = {result.domain.casefold() for result in results}
        results.extend(
            _failed(name, None, "extraction_record_missing")
            for name in domains
            if name.casefold() not in verified
        )
    return results

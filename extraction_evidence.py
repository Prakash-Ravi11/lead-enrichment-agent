"""Prepare a compact, deterministic evidence payload and its source index."""

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict

from browse import DiscoveredLink, DomainResult, EvidenceBlock
from navigation import first_party, normalize_url, registered_domain

_EMAIL = re.compile(
    r"(?<![\w.+-])[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}(?![\w-])",
    re.I,
)
_BOILERPLATE = re.compile(
    r"^(?:skip to main content|all rights reserved|privacy policy|terms of (?:use|service)|learn more|read more|menu|close menu|sign up|log in)\W*$",
    re.I,
)
_TEAM = re.compile(
    r"^(?:(?:meet\s+)?(?:our|the)\s+)?(?:(?:executive|management|founding)\s+)?(?:team|leadership(?: team)?|founders|executives)$",
    re.I,
)
_TITLE = re.compile(
    r"\b(?:ceo|cto|coo|cfo|founder|co[- ]?founder|chief [\w -]{2,45} officer|vice president|director|head of|engineer)\b",
    re.I,
)
_CONTEXT = (
    (
        "investor",
        re.compile(
            r"\b(?:investors?|investment|backed by|funding|venture capital)\b", re.I
        ),
    ),
    (
        "testimonial",
        re.compile(
            r"\b(?:testimonials?|reviews?|case stud(?:y|ies)|customer stor(?:y|ies)|industry leaders)\b",
            re.I,
        ),
    ),
    (
        "customer",
        re.compile(
            r"\b(?:our customers|customer spotlight|customer profiles?)\b", re.I
        ),
    ),
    (
        "partner",
        re.compile(r"\b(?:partners?|partnerships?|advisors?|advisers?)\b", re.I),
    ),
)
_FOCUS = ("identity", "team", "audience", "product", "contact")
_INTENDED_USERS = re.compile(
    r"\b(?:built|designed|made|intended|tailored|ideal|ready|easy to use)\s+for\s+(?P<direct>[^.!?;:—–]{3,105})"
    r"|\b(?:platform|tools?|products?|services?|solutions?|access|workspace)\s+for\s+(?P<product>[^.!?;:—–]{3,105})"
    r"|\b(?:delivers?|provides?|offers?)\s+[^.!?;,:—–]{2,82}\s+to\s+(?P<recipient>(?:businesses|organizations|individuals|consumers|households|communities|institutions)\b[^.!?;,:—–]{0,78})"
    r"|\b(?:easier|affordable|accessible)(?:\s+and\s+\w+)?\s+for\s+(?P<access>[^.!?;,:—–]{3,72}?)(?=\s+to\s+\w+)"
    r"|\bfor your\s+(?P<group>(?:teams?|famil(?:y|ies)|organization|household|community)\b[^.!?;,:—–]{0,58})",
    re.I,
)
_AUDIENCE_OBJECT = re.compile(
    r"^(?:(?:all\s+)?(?:your|its|our)\s+(?:apps?|applications?|infrastructure|data|workflows?|"
    r"(?:voice|chat|AI)\s+agents?)|(?:the\s+)?next era)\b",
    re.I,
)
_AUDIENCE_ACTIVITY = re.compile(
    r"\b(?:adoption|development|deployment|integration|monitoring|automation|business models?|workflows?|processes?)\W*$",
    re.I,
)


def describes_use_instead_of_users(text: str) -> bool:
    return bool(_AUDIENCE_OBJECT.search(text) or _AUDIENCE_ACTIVITY.search(text))


def audience_parts(text: str) -> list[str]:
    return [
        value
        for part in re.split(
            r",\s*(?:and\s+)?|\s+(?:and|or)\s+", text.strip(), flags=re.I
        )
        if (value := part.strip(" .!?"))
    ]


def intended_audiences(text: str):
    for match in _INTENDED_USERS.finditer(text):
        audience = next(value.strip() for value in match.groups() if value).strip()
        if describes_use_instead_of_users(audience):
            continue
        audience = re.split(
            r"\s+(?:from|to|so that|with access to|who|that)\s+"
            r"|\s+(?i:request a demo|get started|start building|get in touch|reach out|talk with sales)\b"
            r"|,\s+(?:and\s+)?(?:we|they|you|our|the company)\b",
            audience,
            maxsplit=1,
            flags=re.I,
        )[0]
        # Retain conjunctions within a descriptor when the second phrase is
        # an activity of the same audience rather than a second audience.
        for segment in audience_parts(audience):
            if _valid_audience(segment):
                yield re.sub(r"^both\s+", "", segment, flags=re.I)


def _valid_audience(audience: str) -> bool:
    first = audience.split()[0].casefold() if audience else ""
    user_noun = re.search(
        r"\b(?:[^\W_]{2,}(?<!s)s|business|firm|family|team|staff|faculty|personnel|public sector|children|people)\b",
        audience,
        re.I,
    )
    occupation = re.search(
        r"\b(?:[^\W_]+(?:ers|ors|ists|ians)|guests|staff|faculty|personnel|"
        r"crews|agents|teams|students|workers|professionals)\s*$",
        audience,
        re.I,
    )
    return bool(
        first
        and user_noun
        and not (
            first.isnumeric()
            or (first.endswith("ing") and not occupation)
            or audience.casefold().endswith("ing")
            or first
            in {
                "this",
                "that",
                "more",
                "less",
                "ready",
                "use",
                "we",
                "you",
                "it",
                "they",
            }
            or audience.count("(") != audience.count(")")
            or describes_use_instead_of_users(audience)
            or not re.search(r"[a-zA-Z]", audience)
            or len(audience.split()) > 12
            or re.search(
                r"\b(?:click|sign up|learn more|read more|our (?:staff|employees|engineering team))\b",
                audience,
                re.I,
            )
        )
    )


def audience_key(value: str) -> tuple[str, ...]:
    words = re.findall(r"[^\W_]+", value.casefold())
    if words[:1] in (["any"], ["every"], ["your"]):
        words = words[1:]
    singular = {
        "businesses": "business",
        "organizations": "organization",
        "teams": "team",
    }
    return tuple(singular.get(word, word) for word in words)


def intended_audience(text: str) -> str | None:
    return next(intended_audiences(text), None)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class EvidenceReference(StrictModel):
    id: str
    original_id: str
    source_url: str
    heading_hierarchy: list[str]
    context_kind: str
    context_label: str
    attribution_context: str | None
    text: str
    links: list[DiscoveredLink]


def audience_context(ref: EvidenceReference) -> str | None:
    return intended_audience(ref.text) or next(
        (
            audience
            for heading in reversed(ref.heading_hierarchy)
            if (audience := intended_audience(heading))
        ),
        None,
    )


def audience_segments(ref: EvidenceReference):
    yield from intended_audiences(ref.text)
    if len(ref.text.split()) >= 4 and not re.fullmatch(
        r"(?:learn|read|see|explore|discover) more[.!]?", ref.text.strip(), re.I
    ):
        for heading in reversed(ref.heading_hierarchy):
            yield from intended_audiences(heading)


class Observation(StrictModel):
    id: str
    kind: str
    value: str
    source_url: str
    anchor_text: str
    evidence_id: str | None
    link_url: str | None


class SelectionStats(StrictModel):
    original_blocks: int
    selected_blocks: int
    original_characters: int
    selected_characters: int
    character_reduction_percent: float
    estimated_input_tokens: int | None = None
    estimated_reserved_tokens: int | None = None
    estimate_method: str | None = None


@dataclass(frozen=True)
class PreparedEvidence:
    domain: str
    namespace: str
    company: str
    payload: str
    selected: dict[str, EvidenceReference]
    sources: dict[str, EvidenceReference]
    observations: dict[str, Observation]
    observed_in_crawl: dict[str, Observation]
    stats: SelectionStats
    exclusions: dict[str, list[str]]


@dataclass(frozen=True)
class _Candidate:
    reference: EvidenceReference
    fields: dict[str, int]


def compact_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _words(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold()))


def _origin_host(domain: str) -> str:
    try:
        origin = normalize_url(domain if "://" in domain else f"https://{domain}")
    except (UnicodeError, ValueError):
        return ""
    return urlsplit(origin).hostname or ""


def company_domain(domain: str) -> str:
    host = _origin_host(domain)
    return registered_domain(host) if host else ""


def team_heading(headings: list[str], company_name: str = "") -> bool:
    organization = r"\s+".join(map(re.escape, company_name.split()))
    branded = rf"(?:(?:meet\s+)?(?:the\s+)?(?:team|leadership team|people|management)\s+(?:behind|at|of)\s+{organization}|who (?:leads|leads and builds)\s+{organization})"
    return any(
        _TEAM.fullmatch(heading.strip())
        or (
            organization
            and re.fullmatch(
                r"(?:meet )?our (?:people|company leaders|management|executive leadership)",
                heading.strip(),
                re.I,
            )
        )
        or (organization and re.fullmatch(branded, heading.strip(), re.I))
        for heading in headings
    )


def _attribution(block: EvidenceBlock) -> str | None:
    path = urlsplit(block.source_url).path.lower()
    if re.search(r"/(?:customers?|case-stud(?:y|ies)|customer-stories)(?:/|$)", path):
        return "customer"
    context = " ".join(
        [*block.heading_hierarchy, block.section_heading or "", block.context_label]
    )
    for category, pattern in _CONTEXT:
        if pattern.search(context):
            return category
    if any(re.search(r"\bcase study\b", link.text, re.I) for link in block.links):
        return "testimonial"
    if re.search(r'[“"][^”"]{55,}[”"]', block.text) and _TITLE.search(block.text):
        return "testimonial"
    return None


def _relevance(reference: EvidenceReference) -> dict[str, int]:
    text = reference.text
    headings = reference.heading_hierarchy
    context = " ".join(headings)
    path = urlsplit(reference.source_url).path.strip("/").lower()
    body = f"{context} {reference.context_label} {text}"
    about_page = bool(re.search(r"(?:^|/)(?:about(?:-[\w-]+)?|company)(?:/|$)", path))
    identity = 12 * bool(
        re.search(r"\babout\b|\bour (?:story|mission)\b", context, re.I)
    )
    identity += 4 * about_page + 3 * (not path)
    identity += 7 * bool(
        re.search(
            r"\b(?:is (?:an?|the)|we (?:build|help|provide|make)|platform for)\b",
            text,
            re.I,
        )
    )
    product = 10 * bool(
        re.search(
            r"\b(?:platform|products?|solutions?|services?|infrastructure|integrations?|voice agents?|APIs?)\b",
            body,
            re.I,
        )
    )
    product += 3 * bool(not path or re.match(r"(?:product|platform|solutions)", path))
    explicit_audience = audience_context(reference)
    audience = (
        17
        if explicit_audience
        else 11
        * bool(
            re.search(
                r"\b(?:for (?:builders|developers|teams|startups|enterprises|businesses|companies|organizations)|intended for|built for|from small businesses|ideal for|designed for|organizations of all kinds)\b",
                body,
                re.I,
            )
        )
    )
    audience += 4 * bool(
        re.search(
            r"\b(?:builders|developers|enterprise|businesses|companies|customers|teams)\b",
            text,
            re.I,
        )
    )
    role_caption = _TITLE.search(text)
    named_card = reference.context_kind == "card" and bool(reference.context_label)
    team = (
        20 * team_heading(headings)
        + 12 * bool(role_caption)
        + 9 * bool(role_caption and named_card)
    )
    team += 4 * bool(
        role_caption and any(link.kind == "linkedin" for link in reference.links)
    )
    contact = 19 * bool(
        _EMAIL.search(text) or any(link.kind == "mailto" for link in reference.links)
    )
    contact += 7 * bool(
        re.search(r"\b(?:contact|support|press|sales)\b", context, re.I)
    )
    if reference.attribution_context:
        identity, product, audience, team, contact = (
            0,
            min(product, 4),
            min(audience, 4),
            0,
            0,
        )
    if "pricing" in path.split("/"):
        identity, team = 0, 0
    return dict(zip(_FOCUS, (identity, team, audience, product, contact), strict=True))


def _deduplicate(candidates: list[_Candidate]) -> list[_Candidate]:
    unique = []
    signatures: dict[tuple, list[tuple[str, set[tuple[str, ...]]]]] = {}
    for candidate in candidates:
        ref = candidate.reference
        scope = (
            tuple(map(_words, ref.heading_hierarchy)),
            _words(ref.context_label),
            ref.attribution_context,
            ref.context_kind,
        )
        text = _words(ref.text)
        words = text.split()
        shingles = set(zip(words, words[1:], words[2:]))
        existing = signatures.setdefault(scope, [])
        # Near matching anonymous cards risks combining separate people's biographies.
        fuzzy = ref.context_kind == "section" or bool(ref.context_label)
        if any(
            text == prior
            or (
                fuzzy
                and len(shingles) >= 10
                and re.findall(r"\d+", text) == re.findall(r"\d+", prior)
                and len(shingles & other) / len(shingles | other) >= 0.85
            )
            for prior, other in existing
        ):
            continue
        existing.append((text, shingles))
        unique.append(candidate)
    return unique


def _addresses(text: str, *, exact: bool = False):
    matches = [_EMAIL.fullmatch(text)] if exact else _EMAIL.finditer(text)
    for match in matches:
        if match is None:
            continue
        local, host = match[0].rsplit("@", 1)
        if len(local) <= 64 and not (
            local.startswith(".") or local.endswith(".") or ".." in local
        ):
            yield f"{local}@{host.lower()}"


def personal_linkedin(url: str) -> bool:
    try:
        parts = urlsplit(normalize_url(url))
        return registered_domain(parts.hostname) == "linkedin.com" and bool(
            re.fullmatch(r"/in/[\w-]+/?", unquote(parts.path), re.I)
        )
    except (UnicodeError, ValueError):
        return False


def _allocate_blocks(
    candidates: list[_Candidate],
    selected: dict[str, EvidenceReference],
    page_counts: Counter,
    context_counts: Counter,
    add_block: Callable[[_Candidate], bool],
) -> None:
    for field in _FOCUS:
        ordered = sorted(
            candidates,
            key=lambda item: (
                -item.fields[field],
                page_counts[item.reference.source_url],
                item.reference.id,
            ),
        )
        for candidate in ordered:
            if not candidate.fields[field] or add_block(candidate):
                break
    for attribution in ("investor", "testimonial", "customer", "partner"):
        options = sorted(
            (
                item
                for item in candidates
                if item.reference.attribution_context == attribution
            ),
            key=lambda item: (
                -int(bool(_TITLE.search(item.reference.text))),
                page_counts[item.reference.source_url],
                item.reference.id,
            ),
        )
        for candidate in options:
            if add_block(candidate):
                break
    remaining = [
        item
        for item in candidates
        if item.reference.id not in selected and sum(item.fields.values()) >= 12
    ]

    def priority(item):
        ref = item.reference
        return sum(item.fields.values()) - 4 * page_counts[ref.source_url], -len(
            ref.text
        )

    while remaining:
        candidate = max(remaining, key=priority)
        remaining.remove(candidate)
        ref = candidate.reference
        if page_counts[ref.source_url] < 12 and (
            ref.attribution_context is None
            or context_counts[ref.attribution_context] < 2
        ):
            add_block(candidate)


def select_evidence(domain: DomainResult, max_chars: int) -> PreparedEvidence:
    company = company_domain(domain.domain)
    namespace = hashlib.blake2s(
        (_origin_host(domain.domain) or domain.domain).encode(), digest_size=6
    ).hexdigest()
    candidates = []
    references: dict[str, EvidenceReference] = {}
    page_titles: dict[str, str] = {}
    emails: dict[str, Observation] = {}
    profiles: dict[tuple[str, str], Observation] = {}
    original_blocks = []
    original_links = []
    exclusions = {}

    def observe(
        link: DiscoveredLink, source: str, evidence_id: str | None = None
    ) -> None:
        if link.source_url != source:
            return
        if link.kind == "mailto" and link.url.lower().startswith("mailto:"):
            recipients = unquote(link.url[7:].partition("?")[0]).split(",")
            for address in (
                address
                for recipient in recipients
                for address in _addresses(recipient.strip(), exact=True)
            ):
                if address not in emails or (
                    evidence_id and emails[address].evidence_id is None
                ):
                    identifier = (
                        emails[address].id
                        if address in emails
                        else f"{namespace}.m{len(emails) + 1}"
                    )
                    emails[address] = Observation(
                        id=identifier,
                        kind="email",
                        value=address,
                        source_url=source,
                        anchor_text=link.text,
                        evidence_id=evidence_id,
                        link_url=link.url,
                    )
        elif link.kind == "linkedin" and evidence_id and personal_linkedin(link.url):
            key = (link.url, evidence_id)
            if key not in profiles:
                profiles[key] = Observation(
                    id=f"{namespace}.p{len(profiles) + 1}",
                    kind="linkedin",
                    value=link.url,
                    source_url=source,
                    anchor_text=link.text,
                    evidence_id=evidence_id,
                    link_url=link.url,
                )

    for page in domain.pages:
        original_blocks.extend(block.model_dump(mode="json") for block in page.evidence)
        original_links.extend(
            link.model_dump(mode="json")
            for link in page.discovered_links
            if link.kind in {"mailto", "linkedin"}
        )
        if not company or not first_party(page.source_url, company):
            continue
        page_titles[page.source_url] = page.title
        for block in page.evidence:
            if block.source_url != page.source_url:
                continue
            key = f"{namespace}.e{len(references) + 1}"
            headings = block.heading_hierarchy or (
                [block.section_heading] if block.section_heading else []
            )
            ref = EvidenceReference(
                id=key,
                original_id=block.id,
                source_url=block.source_url,
                heading_hierarchy=headings,
                context_kind=block.context_kind,
                context_label=block.context_label,
                attribution_context=_attribution(block),
                text=block.text,
                links=[
                    link for link in block.links if link.source_url == block.source_url
                ],
            )
            references[key] = ref
            for link in ref.links:
                observe(link, block.source_url, key)
            for address in _addresses(ref.text):
                if address not in emails:
                    emails[address] = Observation(
                        id=f"{namespace}.m{len(emails) + 1}",
                        kind="email",
                        value=address,
                        source_url=ref.source_url,
                        anchor_text=address,
                        evidence_id=key,
                        link_url=None,
                    )
            fields = _relevance(ref)
            pricing = "pricing" in urlsplit(ref.source_url).path.lower().split("/")
            if not ref.text or _BOILERPLATE.fullmatch(ref.text.strip()):
                reason = "empty_or_boilerplate"
            elif any(_words(heading) == "footer" for heading in headings):
                reason = "footer_text"
            elif pricing and fields["audience"] < 11:
                reason = "pricing_without_audience"
            elif (
                len(ref.text) < 35
                and fields["team"] < 20
                and fields["audience"] < 17
                and fields["contact"] < 19
                and ref.attribution_context != "investor"
            ):
                reason = "insufficient_context"
            else:
                candidates.append(_Candidate(ref, fields))
                continue
            exclusions.setdefault(reason, []).append(key)
        for link in page.discovered_links:
            observe(link, page.source_url)
    for link in domain.discovered_links:
        if link.source_url in page_titles:
            observe(link, link.source_url)

    original_chars = len(
        compact_json(
            {
                "domain": domain.domain,
                "evidence": original_blocks,
                "observed_links": original_links,
            }
        )
    )
    deduplicated = _deduplicate(candidates)
    retained_ids = {item.reference.id for item in deduplicated}
    exclusions["duplicate_evidence"] = [
        item.reference.id
        for item in candidates
        if item.reference.id not in retained_ids
    ]
    candidates = deduplicated
    selected: dict[str, EvidenceReference] = {}
    observations: dict[str, Observation] = {}
    page_counts: Counter = Counter()
    context_counts: Counter = Counter()
    source_ids = {url: str(index) for index, url in enumerate(page_titles, 1)}

    def serialize() -> str:
        source_ids_used = {reference.source_url for reference in selected.values()}
        source_ids_used.update(item.source_url for item in observations.values())
        source_index = {
            source_ids[url]: [url, page_titles[url]]
            for url in page_titles
            if url in source_ids_used
        }
        blocks = [
            {
                "id": ref.id,
                "source": source_ids[ref.source_url],
                "headings": ref.heading_hierarchy,
                "kind": ref.context_kind,
                "label": ref.context_label,
                "attribution": ref.attribution_context,
                "text": ref.text,
            }
            for ref in selected.values()
        ]
        links = [
            {
                "id": item.id,
                "kind": item.kind,
                "value": item.value,
                "source": source_ids[item.source_url],
                "label": item.anchor_text,
                "evidence_id": item.evidence_id
                if item.evidence_id in selected
                else None,
            }
            for item in observations.values()
        ]
        return compact_json(
            {
                "domain": domain.domain,
                "sources": source_index,
                "evidence": blocks,
                "observations": links,
            }
        )

    def add_block(candidate: _Candidate) -> bool:
        ref = candidate.reference
        if ref.id in selected:
            return False
        selected[ref.id] = ref
        if len(serialize()) > max_chars:
            del selected[ref.id]
            return False
        page_counts[ref.source_url] += 1
        context_counts[ref.attribution_context] += 1
        if candidate.fields["team"] >= 12 and not ref.attribution_context:
            for item in profiles.values():
                if item.evidence_id == ref.id:
                    add_observation(item, max_chars)
        return True

    def add_observation(item: Observation, limit: int) -> None:
        observations[item.id] = item
        if len(serialize()) > limit:
            del observations[item.id]

    for item in emails.values():
        add_observation(item, min(max_chars, max(512, max_chars // 5)))
    _allocate_blocks(candidates, selected, page_counts, context_counts, add_block)
    for item in profiles.values():
        if (
            item.evidence_id in selected
            and not selected[item.evidence_id].attribution_context
        ):
            add_observation(item, max_chars)
    payload = serialize() if selected or observations else ""
    exclusions["selection_budget_or_priority"] = [
        item.reference.id for item in candidates if item.reference.id not in selected
    ]
    stats = SelectionStats(
        original_blocks=len(original_blocks),
        selected_blocks=len(selected),
        original_characters=original_chars,
        selected_characters=len(payload),
        character_reduction_percent=round(100 * (1 - len(payload) / original_chars), 2),
    )
    return PreparedEvidence(
        domain.domain,
        namespace,
        company,
        payload,
        selected,
        references,
        observations,
        {item.id: item for item in (*emails.values(), *profiles.values())},
        stats,
        exclusions,
    )

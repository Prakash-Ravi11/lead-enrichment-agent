"""One optional public-profile lookup after first-party enrichment."""

import asyncio
import re
from time import monotonic

import httpx

_LINKEDIN_PROFILE = re.compile(r"https://(?:www\.)?linkedin\.com/in/([\w-]+)/?", re.I)
_ROLE_WORDS = {
    "ceo": "chief executive officer",
    "cto": "chief technology officer",
    "cfo": "chief financial officer",
    "coo": "chief operating officer",
    "cpo": "chief product officer",
    "cmo": "chief marketing officer",
}


def _free_credit(data):
    if not isinstance(data, dict):
        return False
    account = data.get("account")
    key = data.get("key")
    if not isinstance(account, dict) or not isinstance(key, dict):
        return False
    plan_used, plan_limit = account.get("plan_usage"), account.get("plan_limit")
    key_used, key_limit = key.get("usage"), key.get("limit")
    return (
        str(account.get("current_plan")).casefold() in {"researcher", "free"}
        and "paygo_limit" in account
        and account["paygo_limit"] in (None, 0)
        and not account.get("paygo_enabled")
        and account.get("paygo_usage") == 0
        and type(plan_used) is type(plan_limit) is int
        and 0 <= plan_used < plan_limit
        and "limit" in key
        and (
            key_limit is None
            or (type(key_used) is type(key_limit) is int and 0 <= key_used < key_limit)
        )
    )


def _profile_url(row):
    match = _LINKEDIN_PROFILE.fullmatch(
        re.split(r"[?#]", str(row.get("url", "")), 1)[0]
    )
    return f"https://www.linkedin.com/in/{match[1].casefold()}" if match else None


def _matches(rows, name, brand, title):
    normalized_title = title.casefold().replace("co-founder", "cofounder")
    titles = {normalized_title}
    for short, long in _ROLE_WORDS.items():
        if re.search(rf"\b(?:{short}|{long})\b", normalized_title):
            titles.update((short, long))
    if "founder" in normalized_title:
        titles.update(("founder", "cofounder"))
    urls = set()
    role_matches = set()
    for row in rows:
        url = _profile_url(row)
        heading = str(row.get("title", ""))
        excerpt = str(row.get("content", ""))
        if (
            url
            and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", heading, re.I)
            and re.search(rf"(?<!\w){re.escape(brand)}(?!\w)", heading, re.I)
        ):
            urls.add(url)
            context = f"{heading} {excerpt}".casefold().replace(
                "co-founder", "cofounder"
            )
            if not re.search(r"\b(?:former(?:ly)?|previously|ex-)\b", context) and any(
                re.search(rf"(?<!\w){re.escape(role)}(?!\w)", context)
                for role in titles
            ):
                role_matches.add(url)
    return sorted(urls), sorted(role_matches)


async def lookup(record, api_key, deadline, *, transport=None):
    """Return diagnostics only. Search snippets cannot verify employment."""
    leader = next(
        (p for p in record.leadership if not p.linkedin_url and p.evidence_ids), None
    )
    report = {"domain": record.domain, "attempts": 0, "credits": 0}
    if not leader or record.status in {"failed", "blocked"}:
        return dict(report, status="not_needed")
    if not api_key:
        return dict(report, status="disabled")
    brand = record.domain.removeprefix("www.").split(".")[0].replace("-", " ")
    remaining = deadline - monotonic()
    if remaining <= 0:
        return dict(report, status="deadline")
    try:
        async with asyncio.timeout(min(6.0, remaining)):
            async with httpx.AsyncClient(
                base_url="https://api.tavily.com",
                headers={"Authorization": f"Bearer {api_key}"},
                transport=transport,
                timeout=3.0,
                trust_env=False,
            ) as client:
                usage = (await client.get("/usage")).raise_for_status().json()
                if not _free_credit(usage):
                    return dict(report, status="free_credit_unconfirmed")
                report.update(attempts=1, credits=None)
                response = await client.post(
                    "/search",
                    json={
                        "query": f'site:linkedin.com/in/ "{leader.name}" "{brand}" {leader.title}',
                        "search_depth": "basic",
                        "auto_parameters": False,
                        "include_domains": ["linkedin.com"],
                        "max_results": 5,
                        "include_usage": True,
                    },
                )
                data = response.raise_for_status().json()
                if not isinstance(data, dict):
                    return dict(report, status="unavailable")
                usage = data.get("usage")
                credits = usage.get("credits") if isinstance(usage, dict) else None
                if type(credits) is int and credits >= 0:
                    report["credits"] = credits
                rows = data.get("results")
                if not isinstance(rows, list):
                    return dict(report, status="unavailable")
                valid_rows = [row for row in rows if isinstance(row, dict)]
                report["returned_results"] = len(rows)
                report["returned_profile_urls"] = sorted(
                    {url for row in valid_rows if (url := _profile_url(row))}
                )
                matches, role_matches = _matches(
                    valid_rows, leader.name, brand, leader.title
                )
                status = "unverified" if role_matches else "no_match"
                if len(matches) > 1:
                    status = "ambiguous"
                return dict(
                    report,
                    status=status,
                    name=leader.name,
                    candidates=matches,
                    role_matches=role_matches,
                )
    except httpx.HTTPStatusError as exc:
        return dict(report, status=f"http_{exc.response.status_code}")
    except (
        httpx.HTTPError,
        TimeoutError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
    ):
        return dict(report, status="unavailable")

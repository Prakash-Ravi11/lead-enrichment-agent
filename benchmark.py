"""Sanitized run metadata and read-only benchmark summaries."""

import json
import re
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from navigation import registered_domain


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def source_fingerprint() -> str:
    root = Path(__file__).parent
    digest = sha256()
    for path in sorted([*root.glob("*.py"), root / "evidence.js", root / "uv.lock"]):
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def elapsed_metrics(elapsed: float, waited: float | None) -> dict:
    return {
        "elapsed_seconds": elapsed,
        "rate_wait_seconds": waited,
        "wait_percent": 100 * waited / elapsed
        if waited is not None and elapsed
        else None,
        "elapsed_excluding_wait_seconds": max(0, elapsed - waited)
        if waited is not None
        else None,
    }


def finish_run(metadata: dict, rows: list, elapsed: float, status: str) -> dict:
    usage = [row.final.usage for row in rows]
    reported = [item.total_tokens for item in usage if item.total_tokens is not None]
    waits = [item.rate_wait_seconds for item in usage]
    return {
        **metadata,
        "completed_utc": utc_now(),
        "status": status,
        "domains_recorded": len(rows),
        "quota_exhaustion_observed": any(
            row.recovery_stop == "daily_quota"
            or "daily_quota" in (row.measurements or {}).get("rejection_categories", {})
            for row in rows
        ),
        "totals": {
            **elapsed_metrics(
                elapsed, sum(waits) if all(wait is not None for wait in waits) else None
            ),
            "api_requests": sum(item.api_requests for item in usage),
            "requests_with_reported_usage": sum(
                item.api_requests_with_reported_usage for item in usage
            ),
            "reported_tokens": sum(reported) if reported or not usage else None,
        },
    }


def _number(value, decimals=2):
    return f"{value:.{decimals}f}" if isinstance(value, (int, float)) else "N/A"


def _domain(value):
    return (
        value
        if isinstance(value, str)
        and re.fullmatch(r"[a-z0-9.-]{1,253}", value)
        and registered_domain(value)
        else "Invalid domain"
    )


def _table(headers, rows):
    for row in (headers, ["---"] * len(headers), *rows):
        print("| " + " | ".join(map(str, row)) + " |")


def print_summary(root: Path, run_id: str | None = None) -> bool:
    if run_id and not re.fullmatch(r"run-[a-zA-Z0-9_-]{4,80}", run_id):
        return False
    if not root.is_dir():
        return False
    paths = (
        [root / run_id]
        if run_id
        else sorted(
            root.glob("run-*"), key=lambda path: path.stat().st_mtime, reverse=True
        )
    )
    for path in paths:
        try:
            rows = json.loads((path / "benchmark.json").read_text(encoding="utf-8"))[
                "domains"
            ]
        except (OSError, ValueError, KeyError):
            continue
        try:
            metadata = json.loads((path / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            metadata = {}
        print(f"### {path.name}")
        if totals := metadata.get("totals"):
            print(
                f"Run wall time {_number(totals.get('elapsed_seconds'))} s, measured wait {_number(totals.get('rate_wait_seconds'))} s ({_number(totals.get('wait_percent'))}%).\n"
            )
        else:
            print(
                "Historical domain measurements. Run wall time and split timings are unavailable.\n"
            )
        performance, coverage = [], []
        failures, rejections = Counter(), Counter()
        for index, row in enumerate(rows, 1):
            name = _domain(row.get("domain"))
            initial, final, recovery = (
                row[key] for key in ("initial", "final", "recovery_usage")
            )
            usage = final["usage"]
            detail = row.get("measurements") or {}
            clocks = detail.get("duration_seconds") or {}
            browser = [
                clocks.get(key)
                for key in ("navigation", "dom_readiness", "dom_extraction")
            ]
            verification = [
                clocks.get(key)
                for key in ("initial_verification", "recovery_verification")
            ]
            rate = elapsed_metrics(
                usage["duration_seconds"], usage.get("rate_wait_seconds")
            )
            performance.append(
                [
                    name,
                    _number(rate["elapsed_seconds"]),
                    _number(rate["rate_wait_seconds"]),
                    _number(rate["wait_percent"]),
                    _number(
                        sum(v for v in browser if v is not None)
                        if any(v is not None for v in browser)
                        else None
                    ),
                    _number((detail.get("provider") or {}).get("provider_request")),
                    _number(
                        sum(verification)
                        if all(v is not None for v in verification)
                        else None
                    ),
                ]
            )
            selection = detail.get("selection") or {}
            if not selection and not detail:
                try:
                    archived = json.loads(
                        (path / f"domain-{index:03}.json").read_text(encoding="utf-8")
                    )["domains"][0]
                    selection = archived["initial_extraction"]["selection"] or {}
                except (OSError, ValueError, KeyError, IndexError):
                    pass
            count = (
                f"{selection['selected_blocks']}/{selection['original_blocks']}"
                if selection
                else "N/A"
            )
            coverage.append(
                [
                    name,
                    _number(initial["confidence_score"]),
                    _number(final["confidence_score"]),
                    usage["api_requests"],
                    usage.get("prompt_tokens")
                    if usage.get("prompt_tokens") is not None
                    else "N/A",
                    usage.get("completion_tokens")
                    if usage.get("completion_tokens") is not None
                    else "N/A",
                    usage["total_tokens"]
                    if usage.get("total_tokens") is not None
                    else "N/A",
                    count,
                    _number(selection.get("character_reduction_percent")),
                    recovery["pages_attempted"],
                    recovery["api_requests"],
                    f"{len(initial.get('missing_fields', []))}->{len(final.get('missing_fields', []))}"
                    if "missing_fields" in initial
                    else "N/A",
                    final["rejected_candidates"],
                ]
            )
            for target, field in (
                (failures, "failure_categories"),
                (rejections, "rejection_categories"),
            ):
                target.update(
                    {
                        key: value
                        for key, value in detail.get(field, {}).items()
                        if re.fullmatch(r"[a-z_]+(?:, [a-z_]+)*", key)
                        and type(value) is int
                    }
                )
        _table(
            [
                "Domain",
                "Elapsed s",
                "Wait s",
                "Wait %",
                "Browser/DOM s",
                "Provider request s",
                "Verification s",
            ],
            performance,
        )
        print()
        _table(
            [
                "Domain",
                "Initial",
                "Final",
                "Calls",
                "Prompt",
                "Completion",
                "Tokens",
                "Blocks selected",
                "Char reduction %",
                "Recovery pages",
                "Recovery calls",
                "Missing fields",
                "Rejected",
            ],
            coverage,
        )
        for label, counts in [
            ("Failure categories", failures),
            ("Rejection categories", rejections),
        ]:
            print(
                f"\n{label} | "
                + (
                    ", ".join(
                        f"{name} ({count})" for name, count in sorted(counts.items())
                    )
                    if counts
                    else "No categories recorded."
                )
            )
        return True
    return False

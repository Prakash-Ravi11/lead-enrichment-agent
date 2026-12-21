"""Command-line entry point for fresh enrichment and saved-evidence diagnostics."""

import argparse
import asyncio
import json
import os
from collections.abc import Sequence
from pathlib import Path
from sys import version_info
from tempfile import NamedTemporaryFile, mkdtemp
from time import perf_counter

from dotenv import dotenv_values
from pydantic import BaseModel

from benchmark import (
    finish_run,
    print_summary,
    source_fingerprint,
    utc_now,
)
from browse import MAX_PAGES, CrawlSettings, crawl_domains
from extract import ExtractionSettings, extract_saved
from groq_provider import DEFAULT_MODEL, FREE_MODELS, FREE_RPM, FREE_TPM
from pipeline import enrich_domains
from recovery import RecoverySettings, recover_saved
from verify import verify_saved

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]
DEFAULT_FINAL = Path("output.json")
BENCHMARK_ROOT = Path("artifacts/benchmark")
DEFAULT_OUTPUT = Path("artifacts/crawl_evidence.json")
DEFAULT_EXTRACTION = Path("artifacts/extraction_results.json")
DEFAULT_DRY_RUN = Path("artifacts/extraction_dry_run.json")
DEFAULT_VERIFIED = Path("artifacts/verified_results.json")
DEFAULT_RECOVERED = Path("artifacts/recovered_results.json")
DEFAULT_RECOVERY_EVIDENCE = Path("artifacts/recovery_evidence.json")
DEFAULT_RECOVERY_PLAN = Path("artifacts/recovery_plan.json")
ROOT_ENV = Path(__file__).resolve().with_name(".env")


def write_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            staging = Path(handle.name)
            json.dump(
                document,
                handle,
                ensure_ascii=False,
                indent=2,
            )
            handle.write("\n")
        staging.replace(path)
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)


def write_results(path: Path, results: Sequence[BaseModel]) -> None:
    write_json(
        path, {"domains": [result.model_dump(mode="json") for result in results]}
    )


def _read_domains(path: Path, parser: argparse.ArgumentParser) -> list[dict]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        parser.error(f"Could not read saved JSON at {path}")
    entries = document.get("domains") if isinstance(document, dict) else None
    if (
        not isinstance(entries, list)
        or not entries
        or any(
            not isinstance(entry, dict)
            or not isinstance(entry.get("domain"), str)
            or not entry["domain"].strip()
            for entry in entries
        )
    ):
        parser.error(
            "Expected a saved JSON artifact with a nonempty domains array and a name for each domain"
        )
    return entries


def _llm_settings(value) -> ExtractionSettings:
    return ExtractionSettings(
        model=value("GROQ_MODEL", DEFAULT_MODEL).strip(),
        max_attempts=int(value("MAX_EXTRACTION_ATTEMPTS", "2")),
        max_evidence_chars=int(value("MAX_EVIDENCE_CHARS", "10000")),
        max_output_tokens=int(value("MAX_OUTPUT_TOKENS", "2000")),
        timeout_seconds=float(value("GROQ_TIMEOUT_SECONDS", "30")),
        token_limit_per_minute=int(value("GROQ_TOKEN_LIMIT_PER_MINUTE", str(FREE_TPM))),
        request_limit_per_minute=int(
            value("GROQ_REQUEST_LIMIT_PER_MINUTE", str(FREE_RPM))
        ),
    )


def _groq_credentials(value, dry_run: bool = False) -> tuple[str, bool]:
    if dry_run:
        return "", False
    return (
        value("GROQ_API_KEY", "").strip(),
        value("GROQ_FREE_PLAN_CONFIRMED", "false").strip().lower() == "true",
    )


def _private_config_paths(env_file: Path | None) -> set[Path]:
    return {
        path.resolve()
        for path in (
            ROOT_ENV,
            ROOT_ENV.with_name(".env.example"),
            ROOT_ENV.parent / "tests" / ".env",
            env_file or ROOT_ENV,
        )
    }


def _run_fresh(
    args, crawl: CrawlSettings, value, parser: argparse.ArgumentParser
) -> int:
    output = args.output or DEFAULT_FINAL
    historical = {
        DEFAULT_OUTPUT,
        DEFAULT_EXTRACTION,
        DEFAULT_DRY_RUN,
        DEFAULT_VERIFIED,
        DEFAULT_RECOVERED,
        DEFAULT_RECOVERY_PLAN,
        DEFAULT_RECOVERY_EVIDENCE,
    }
    protected = {path.resolve() for path in historical} | _private_config_paths(
        args.env_file
    )
    destination = output.resolve()
    if destination in protected or destination.is_relative_to(BENCHMARK_ROOT.resolve()):
        parser.error(
            "Choose an output path outside saved diagnostics and private configuration"
        )
    try:
        llm = _llm_settings(value)
        reserve = int(value("RECOVERY_RESERVED_PAGES", "2"))
        if not 0 <= reserve <= 2:
            raise ValueError
        recovery = RecoverySettings(
            max_pages=int(value("RECOVERY_MAX_PAGES", "2")),
            max_requests=int(value("RECOVERY_MAX_ATTEMPTS", "2")),
            deadline_seconds=float(
                value("RECOVERY_DEADLINE_SECONDS", str(crawl.deadline_seconds))
            ),
            timeout_ms=crawl.timeout_ms,
            fresh_budget=True,
            fresh_total_pages=crawl.max_pages,
            fresh_reserved_pages=min(reserve, crawl.max_pages - 1),
            fresh_total_requests=llm.max_attempts,
        )
    except ValueError:
        parser.error(
            "Invalid extraction or recovery settings. Check the model and resource limits"
        )

    started = perf_counter()
    started_utc = utc_now()
    BENCHMARK_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=BENCHMARK_ROOT))
    print(f"Run diagnostics: {BENCHMARK_ROOT / run_dir.name}", flush=True)
    benchmark = []
    key, confirmed = _groq_credentials(value)
    search_key = (
        value("TAVILY_API_KEY", "").strip()
        if value("TAVILY_FREE_PLAN_CONFIRMED", "false").strip().lower() == "true"
        else ""
    )
    provider_name = value("LLM_PROVIDER", "groq").strip()
    metadata = {
        "schema_version": 1,
        "run_id": run_dir.name,
        "started_utc": started_utc,
        "completed_utc": None,
        "status": "running",
        "source_sha256": source_fingerprint(),
        "python_version": ".".join(map(str, version_info[:3])),
        "provider": "groq" if provider_name.casefold() == "groq" else None,
        "model": llm.model if llm.model in FREE_MODELS else None,
        "requested_domains": len(args.domains or DEFAULT_DOMAINS),
        "free_tier": "confirmed"
        if confirmed
        and key
        and provider_name.casefold() == "groq"
        and llm.model in FREE_MODELS
        else "unavailable",
        "configuration": {
            "page_limit": crawl.max_pages,
            "reserved_recovery_pages": recovery.fresh_reserved_pages,
            "api_request_limit": llm.max_attempts,
            "recovery_api_limit": recovery.max_requests,
            "domain_deadline_seconds": crawl.deadline_seconds,
            "navigation_timeout_ms": crawl.timeout_ms,
            "recovery_deadline_seconds": recovery.deadline_seconds,
            "provider_timeout_seconds": llm.timeout_seconds,
            "max_evidence_chars": llm.max_evidence_chars,
            "max_output_tokens": llm.max_output_tokens,
            "local_token_limit_per_minute": llm.token_limit_per_minute,
            "local_request_limit_per_minute": llm.request_limit_per_minute,
            "headed": args.headed,
        },
    }
    write_json(run_dir / "run.json", metadata)

    def persist(records, trace):
        write_results(run_dir / f"domain-{len(records):03}.json", [trace])
        benchmark.append(trace.benchmark)
        write_results(run_dir / "benchmark.json", benchmark)
        write_results(run_dir / "output.json", records)
        write_results(output, records)
        latest = records[-1]
        print(
            f"{latest.domain} | {latest.status} | {trace.benchmark.initial.confidence_score:.2f} -> {latest.confidence_score:.2f} | {latest.usage.pages_attempted} pages | {latest.usage.api_requests} API requests",
            flush=True,
        )

    status = "error"
    try:
        records = asyncio.run(
            enrich_domains(
                args.domains or DEFAULT_DOMAINS,
                crawl,
                llm,
                recovery,
                api_key=key,
                confirmed=confirmed,
                provider_name=provider_name,
                search_key=search_key,
                headed=args.headed,
                persist=persist,
            )
        )
        status = (
            "blocked_or_failed_domains"
            if any(record.status in {"blocked", "failed"} for record in records)
            else "completed"
        )
    except KeyboardInterrupt:
        status = "interrupted"
        print(f"Interrupted. Completed domains remain checkpointed in {run_dir}")
        return 130
    finally:
        write_json(
            run_dir / "run.json",
            finish_run(metadata, benchmark, round(perf_counter() - started, 6), status),
        )
    print(f"Wrote {output}")
    return int(status != "completed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enrich company domains or run an individual diagnostic stage"
    )
    parser.add_argument("--domains", nargs="+", metavar="DOMAIN")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--crawl-only",
        action="store_true",
        help="Write rendered crawl evidence without inference",
    )
    modes.add_argument(
        "--extract-only",
        action="store_true",
        help="Use saved crawl evidence for Phase 2 extraction",
    )
    modes.add_argument(
        "--verify-only", action="store_true", help="Verify saved extractions offline"
    )
    modes.add_argument(
        "--recover-only",
        action="store_true",
        help="Recover gaps in verified results within bounded budgets",
    )
    modes.add_argument(
        "--benchmark-summary",
        nargs="?",
        const="",
        metavar="RUN_ID",
        help="Print the latest or named saved benchmark without network access",
    )
    parser.add_argument("--max-pages", type=int, choices=range(1, MAX_PAGES + 1))
    parser.add_argument(
        "--input",
        type=Path,
        help="Saved input JSON for the selected mode",
    )
    parser.add_argument(
        "--evidence", type=Path, help="Saved crawl JSON for verification or recovery"
    )
    parser.add_argument(
        "--extraction", type=Path, help="Original extraction JSON for recovery"
    )
    parser.add_argument(
        "--new-evidence",
        type=Path,
        help="Write additional recovery pages to this JSON file",
    )
    parser.add_argument(
        "--fresh-budget",
        action="store_true",
        help="Count the initial crawl and inference against total budgets",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare extraction or recovery without network or API calls",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--env-file",
        type=Path,
        help="Optional dotenv configuration path (default .env)",
    )
    parser.add_argument(
        "--headed", action="store_true", help="Show the Chromium window"
    )
    args = parser.parse_args(argv)
    if args.benchmark_summary is not None:
        if not print_summary(BENCHMARK_ROOT, args.benchmark_summary or None):
            parser.error("No readable saved benchmark found for that run")
        return 0
    private = _private_config_paths(args.env_file)
    if any(
        path and path.resolve() in private for path in (args.output, args.new_evidence)
    ):
        parser.error("Output paths must be separate from private configuration")
    if not args.recover_only and (
        args.extraction or args.new_evidence or args.fresh_budget
    ):
        parser.error(
            "--extraction, --new-evidence and --fresh-budget require --recover-only"
        )
    if args.verify_only:
        if (
            args.headed
            or args.max_pages is not None
            or args.dry_run
            or args.env_file is not None
        ):
            parser.error(
                "Verification reads saved input and evidence without crawl or API settings"
            )
        source = args.input or DEFAULT_EXTRACTION
        evidence = args.evidence or DEFAULT_OUTPUT
        output = args.output or DEFAULT_VERIFIED
        if output.resolve() in {source.resolve(), evidence.resolve()}:
            parser.error(
                "Choose an output path different from the saved input and evidence"
            )
        results = verify_saved(
            _read_domains(source, parser), _read_domains(evidence, parser), args.domains
        )
        write_results(output, results)
        for result in results:
            print(
                f"{result.domain} | {result.status} | confidence {result.confidence_score:.4f} | {len(result.recovery_queue)} recovery items"
            )
        print(f"Wrote {output}")
        return int(any(result.status == "failed" for result in results))
    if args.evidence is not None and not args.recover_only:
        parser.error("--evidence requires --verify-only or --recover-only")
    offline_recovery = args.recover_only and args.dry_run
    if (
        args.env_file is not None
        and not offline_recovery
        and not args.env_file.is_file()
    ):
        parser.error("The specified dotenv file does not exist")
    config = (
        {}
        if offline_recovery
        else dotenv_values(args.env_file or ROOT_ENV, interpolate=False)
    )

    def value(name: str, default: str) -> str:
        return os.getenv(name) or config.get(name) or default

    if args.recover_only:
        source = args.input or DEFAULT_VERIFIED
        evidence = args.evidence or DEFAULT_OUTPUT
        extraction = args.extraction or DEFAULT_EXTRACTION
        output = args.output or (
            DEFAULT_RECOVERY_PLAN if args.dry_run else DEFAULT_RECOVERED
        )
        acquired = args.new_evidence or DEFAULT_RECOVERY_EVIDENCE
        protected = private | {
            p.resolve()
            for p in (
                source,
                evidence,
                extraction,
                DEFAULT_VERIFIED,
                DEFAULT_OUTPUT,
                DEFAULT_EXTRACTION,
            )
        }
        if output.resolve() in protected or (
            not args.dry_run
            and (
                acquired.resolve() in protected
                or output.resolve() == acquired.resolve()
            )
        ):
            parser.error(
                "Recovery input, output and additional evidence paths must remain separate"
            )
        try:
            llm = _llm_settings(value)
            recovery = RecoverySettings(
                max_pages=args.max_pages
                if args.max_pages is not None
                else int(value("RECOVERY_MAX_PAGES", "3")),
                max_requests=int(value("RECOVERY_MAX_ATTEMPTS", "2")),
                deadline_seconds=float(
                    value(
                        "RECOVERY_DEADLINE_SECONDS",
                        value("DOMAIN_DEADLINE_SECONDS", "120"),
                    )
                ),
                timeout_ms=int(value("REQUEST_TIMEOUT_MS", "20000")),
                fresh_budget=args.fresh_budget,
                fresh_total_pages=int(value("MAX_PAGES_PER_DOMAIN", "6")),
                fresh_reserved_pages=int(value("RECOVERY_RESERVED_PAGES", "2")),
                fresh_total_requests=llm.max_attempts,
            )
        except ValueError:
            parser.error(
                "Invalid recovery settings. Check the page, inference and deadline budgets"
            )

        def persist(records, pages):
            if not args.dry_run:
                write_results(acquired, pages)
            write_results(output, records)
            latest = records[-1]
            print(
                f"{latest.domain} | {latest.original_confidence_score:.4f} -> {latest.confidence_score:.4f} | {latest.stop_reason}",
                flush=True,
            )

        key, confirmed = _groq_credentials(value, args.dry_run)
        records = asyncio.run(
            recover_saved(
                _read_domains(source, parser),
                _read_domains(extraction, parser),
                _read_domains(evidence, parser),
                recovery,
                llm,
                dry_run=args.dry_run,
                domains=args.domains,
                headed=args.headed,
                key=key,
                confirmed=confirmed,
                provider_name="" if args.dry_run else value("LLM_PROVIDER", "").strip(),
                persist=persist,
            )
        )
        print(f"Wrote {output}")
        return int(any(record.status == "failed" for record in records))

    if args.extract_only:
        if args.headed or args.max_pages is not None:
            parser.error("--headed and --max-pages apply to crawling")
        source = args.input or DEFAULT_OUTPUT
        output = args.output or (
            DEFAULT_DRY_RUN if args.dry_run else DEFAULT_EXTRACTION
        )
        if source.resolve() == output.resolve():
            parser.error("Choose an output path different from the saved crawl input")
        if value("LLM_PROVIDER", "groq").strip().lower() != "groq":
            parser.error("Only LLM_PROVIDER=groq is supported for extraction")
        try:
            settings = _llm_settings(value)
        except ValueError:
            parser.error(
                "Invalid extraction settings. Check the model, attempt limit, and evidence and output budgets"
            )
        entries = _read_domains(source, parser)
        results = []
        key, confirmed = _groq_credentials(value, args.dry_run)
        for record in extract_saved(
            entries,
            args.domains,
            settings,
            api_key=key,
            free_plan_confirmed=confirmed,
            dry_run=args.dry_run,
        ):
            results.append(record)
            write_results(output, results)
            selected = (
                f" | {record.selection.selected_blocks}/{record.selection.original_blocks} blocks"
                if record.selection
                else ""
            )
            print(
                f"{record.domain} | {record.status}{selected} | {record.usage.attempts} API attempts | {len(record.issues)} issues"
            )
        print(f"Wrote {output}")
        return int(any(record.status == "failed" for record in results))

    if args.input is not None or args.dry_run:
        parser.error(
            "Use --input with --extract-only, --verify-only or --recover-only, and --dry-run with extraction or recovery"
        )
    try:
        settings = CrawlSettings(
            max_pages=args.max_pages
            if args.max_pages is not None
            else int(value("MAX_PAGES_PER_DOMAIN", "6")),
            timeout_ms=int(value("REQUEST_TIMEOUT_MS", "30000")),
            deadline_seconds=float(value("DOMAIN_DEADLINE_SECONDS", "120")),
        )
    except ValueError as exc:
        parser.error(f"Invalid crawler settings. {exc}")
    if not args.crawl_only:
        return _run_fresh(args, settings, value, parser)
    results = asyncio.run(
        crawl_domains(args.domains or DEFAULT_DOMAINS, settings, headed=args.headed)
    )
    output = args.output or DEFAULT_OUTPUT
    write_results(output, results)
    for result in results:
        print(
            f"{result.domain} | {result.status} | {result.pages_successful}/{result.pages_attempted} pages | "
            f"{result.evidence_blocks} evidence blocks | {len(result.errors)} errors"
        )
    print(f"Wrote {output}")
    return 0 if all(result.status == "complete" for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Score the reviewed retrieval benchmark from local JSON inputs."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from urllib.parse import unquote, urlsplit

FIELDS = ("overview", "audience", "email", "leadership", "linkedin")
STAGES = (
    "website_discovery",
    "dom_capture",
    "evidence_selection",
    "llm_extraction",
    "verification",
    "recovery",
    "unknown",
)
UNJUDGED = ("ambiguous", "unverifiable", "unjudged", "supported_outside_reference")
SCORES = ("precision", "recall", "f1")
ROLE_ALIASES = {
    "chief executive officer": "ceo",
    "chief technology officer": "cto",
    "chief product officer": "cpo",
    "chief operating officer": "coo",
    "chief financial officer": "cfo",
    "chief marketing officer": "cmo",
    "chief revenue officer": "cro",
    "founder": "cofounder",
    "co founder": "cofounder",
}


def words(value):
    value = unicodedata.normalize("NFKD", value.casefold())
    value = "".join(char for char in value if not unicodedata.combining(char))
    return " ".join(re.findall(r"[^\W_]+", value))


def normalize_name(value):
    # The reference set needs case, diacritic and punctuation equivalence.
    # Do not infer nicknames, initials, or fuzzy identity matches.
    return words(re.sub(r"['’]", "", value))


def roles(title):
    # Preserve qualified office names like "President, Technology and Business".
    cleaned = re.sub(
        r",\s*(figma|stripe|linear|postman|supabase|vapi|cloudflare)\s*$",
        "",
        title,
        flags=re.I,
    )
    qualified = re.match(r"\s*president\s*,", cleaned, flags=re.I)
    parts = (
        [cleaned]
        if qualified
        else re.split(r"\s*(?:&|/|,)\s*|\s+and\s+", cleaned, flags=re.I)
    )
    return [ROLE_ALIASES.get(role, role) for part in parts if (role := words(part))]


def normalize_profile(url):
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    slug = unquote(parsed.path).rstrip("/")
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not (host == "linkedin.com" or host.endswith(".linkedin.com"))
        or not re.fullmatch(r"/in/[^/]+", slug, flags=re.I)
    ):
        return None
    return slug.casefold()


def identities(item):
    if item["field"] == "leadership":
        return [(normalize_name(item["person"]), role) for role in roles(item["role"])]
    if item["field"] == "linkedin":
        return [
            (normalize_name(item["person"]), normalize_profile(item["profile_url"]))
        ]
    if item["field"] == "email":
        return [item["email"].strip().casefold()]
    return [item.get("reference_id", item.get("id"))]


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(tp, fp, fn):
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "reference_n": tp + fn,
        "judged_prediction_n": tp + fp,
        "f1_denominator": 2 * tp + fp + fn,
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
    }


def score_cell(references, predictions, scope, *, field):
    by_identity = {}
    eligible = {}
    for item in references:
        identities_for_item = identities(item)
        if len(identities_for_item) != 1 or identities_for_item[0] in by_identity:
            raise ValueError(f"Non-atomic or duplicate reference: {item['id']}")
        by_identity[identities_for_item[0]] = item
        if item["eligibility"] == "provisional" and (
            scope == "website" or item["availability"] == "captured"
        ):
            eligible[item["id"]] = item

    matched, seen, false = set(), set(), []
    audit = Counter()
    atomic_predictions = 0
    prediction_audit = []
    for prediction in predictions:
        candidates = identities(prediction) or [None]
        for identity in candidates:
            atomic_predictions += 1
            item = by_identity.get(identity)
            reference_id = item["id"] if item else None
            if prediction.get("reference_id") and not item:
                raise ValueError(f"Unknown reference: {prediction['reference_id']}")
            judgment = prediction.get("judgment")
            if judgment is None:
                if reference_id in eligible:
                    judgment = "tp"
                elif item and item["eligibility"] == "ambiguous":
                    judgment = "ambiguous"
                elif item:
                    judgment = "supported_outside_reference"
                else:
                    judgment = "unjudged"
            elif judgment not in (*UNJUDGED, "incorrect", "irrelevant"):
                raise ValueError(f"Unknown judgment: {judgment}")

            atom = prediction.get("atom", prediction["text"])
            signature = identity if identity is not None else words(atom)
            if signature in seen:
                judgment = "duplicate"
            seen.add(signature)
            if judgment == "tp":
                matched.add(reference_id)
            elif judgment in {"incorrect", "irrelevant"}:
                false.append(atom)
            else:
                audit[judgment] += 1
            prediction_audit.append(
                {"atom": atom, "reference_id": reference_id, "judgment": judgment}
            )

    missed = sorted(set(eligible) - matched)
    result = metrics(len(matched), len(false), len(missed))
    result.update(
        unjudged_predictions=sum(audit[key] for key in UNJUDGED),
        ambiguous_references=sum(
            item["eligibility"] == "ambiguous"
            and (scope == "website" or item["availability"] == "captured")
            for item in references
        ),
        atomic_predictions=atomic_predictions,
        audit=dict(sorted(audit.items())),
        matched=sorted(matched),
        missed=missed,
        false=false,
        prediction_audit=prediction_audit,
    )
    if field == "email":
        result["contacts_by_type"] = {
            kind: {
                "reference_n": len(group),
                "tp": sum(key in matched for key in group),
                "fn": sum(key in missed for key in group),
            }
            for kind, group in group_contacts(eligible).items()
        }
    return result


def group_contacts(items):
    groups = defaultdict(list)
    for key, item in items.items():
        groups[item["contact_type"]].append(key)
    return groups


def pool(cells):
    report = metrics(*(sum(cell[key] for cell in cells) for key in ("tp", "fp", "fn")))
    for key in ("atomic_predictions", "unjudged_predictions", "ambiguous_references"):
        report[key] = sum(cell[key] for cell in cells)
    audit = Counter()
    contacts = defaultdict(Counter)
    for cell in cells:
        audit.update(cell.get("audit", {}))
        for kind, counts in cell.get("contacts_by_type", {}).items():
            contacts[kind].update(counts)
    report["audit"] = dict(sorted(audit.items()))
    if contacts:
        report["contacts_by_type"] = dict(sorted(contacts.items()))
    return report


def macro(cells):
    result = {"cells_n": len(cells)}
    for key in SCORES:
        defined = [cell[key] for cell in cells if cell[key] is not None]
        result[key] = {
            "value": mean(defined) if defined else None,
            "denominator": len(defined),
        }
    return result


def stage_rate(outcomes, denominator_name):
    counts = Counter(outcomes)
    known = counts[True] + counts[False]
    return {
        "yes": counts[True],
        "no": counts[False],
        "unknown": counts[None],
        "eligible_n": sum(counts.values()),
        "denominator": denominator_name,
        "rate_among_known": divide(counts[True], known),
    }


def stage_report(selected, matches, stage_rows, baseline_matches=None):
    rows = {item["id"]: stage_rows[item["id"]] for item in selected}
    reached = [row for row in rows.values() if row["source_reached"]]
    captured = [row for row in reached if row["captured"]]
    sent = [row for row in captured if row["prompt_sent"] is True]
    proposed = [
        key for key, row in rows.items() if row["proposed_by_any_route"] is True
    ]
    if baseline_matches is None:
        initially_missing = {
            key for key, row in rows.items() if not row["initial_verified"]
        }
        recovery_base = "Reference facts missed by initial verification"
    else:
        initially_missing = set(rows) - baseline_matches
        recovery_base = "Reference facts missed by final frozen blind output"
    captured_missing = {key for key in initially_missing if rows[key]["captured"]}

    missed = set(rows) - matches
    misses = defaultdict(list)
    for key in sorted(missed):
        misses[rows[key]["miss_stage"]].append(key)
    return {
        "discovery": stage_rate(
            (row["source_reached"] for row in rows.values()), "Eligible reference facts"
        ),
        "dom_capture": stage_rate(
            (row["captured"] for row in reached),
            "Reference facts with a reached source",
        ),
        "evidence_selection": stage_rate(
            (row["prompt_sent"] for row in captured),
            "Captured reference facts, including facts handled outside the prompt",
        ),
        "llm_extraction": stage_rate(
            (row["proposed_by_llm"] for row in sent),
            "Facts with evidence known to appear in a logged prompt",
        ),
        "historical_verification": stage_rate(
            (
                key in (matches if baseline_matches is None else baseline_matches)
                for key in proposed
            ),
            "Trace-visible correct proposals in the original run, including deterministic proposals",
        ),
        "recovery": stage_rate(
            (key in matches for key in initially_missing), recovery_base
        ),
        "recovery_on_saved_evidence": stage_rate(
            (key in matches for key in captured_missing),
            f"{recovery_base} and available in the saved crawl evidence",
        ),
        "miss_attribution": {
            stage: {
                "count": len(misses[stage]),
                "share": divide(len(misses[stage]), len(missed)),
                "reference_ids": misses[stage],
            }
            for stage in STAGES
        },
    }


def evaluate(label_data, prediction_data, stage_data):
    labels = defaultdict(list)
    for item in label_data["labels"]:
        labels[item["domain"], item["field"]].append(item)
    if len({item["id"] for item in label_data["labels"]}) != len(label_data["labels"]):
        raise ValueError("Reference IDs must be unique")

    report = {
        "review_date": label_data["review_date"],
        "ranking": stage_data["ranking"],
        "scopes": {},
    }
    for scope in ("captured", "website"):
        scopes = report["scopes"][scope] = {}
        for cohort, domains in prediction_data["cohorts"].items():
            cells = {}
            for domain, predictions in domains.items():
                for field in FIELDS:
                    cells[domain, field] = score_cell(
                        labels[domain, field],
                        [p for p in predictions if p["field"] == field],
                        scope,
                        field=field,
                    )
            companies = {
                domain: pool([cells[domain, field] for field in FIELDS])
                for domain in domains
            }
            fields = {
                field: pool([cells[domain, field] for domain in domains])
                for field in FIELDS
            }
            matches = {key for cell in cells.values() for key in cell["matched"]}
            selected = [
                item
                for domain in domains
                for field in FIELDS
                for item in labels[domain, field]
                if item["eligibility"] == "provisional"
                and (scope == "website" or item["availability"] == "captured")
            ]
            baseline = None
            if cohort in {"offline_replay", "corrected_offline_replay"}:
                baseline = {
                    key
                    for domain in scopes["frozen_blind"]["per_company_field"].values()
                    for field in domain.values()
                    for key in field["matched"]
                }
            scopes[cohort] = {
                "companies_n": len(domains),
                "micro": pool(list(cells.values())),
                "macro_by_company": macro(list(companies.values())),
                "macro_by_field": macro(list(fields.values())),
                "macro_by_company_field": macro(list(cells.values())),
                "per_company": companies,
                "per_field": fields,
                "per_company_field": {
                    domain: {field: cells[domain, field] for field in FIELDS}
                    for domain in domains
                },
                "stages": stage_report(selected, matches, stage_data["rows"], baseline),
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument(
        "--prediction-ledger",
        type=Path,
        help="Use an additional offline prediction ledger.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write metrics JSON to this path. Defaults to stdout.",
    )
    args = parser.parse_args()
    paths = (
        args.data_dir / "reference_labels.json",
        args.prediction_ledger or args.data_dir / "prediction_ledger.json",
        args.data_dir / "stage_ledger.json",
    )
    inputs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    result = json.dumps(evaluate(*inputs), indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()

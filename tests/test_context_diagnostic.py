"""Paired verifier diagnostic using the same claims, links and visible text."""

from collections import Counter
from typing import NamedTuple

import pytest
from test_verify import BASE, block, ceo, link, page

from browse import DomainResult
from extract import ExtractionRecord, ResolvedLeader, UsageStats
from extraction_evidence import select_evidence
from groq_provider import DEFAULT_MODEL
from verify import verify_domain


class ConfusionMatrix(NamedTuple):
    tp: int
    fp: int
    tn: int
    fn: int

    @classmethod
    def from_pairs(cls, pairs):
        counts = Counter(pairs)
        return cls(
            counts[True, True],
            counts[False, True],
            counts[False, False],
            counts[True, False],
        )

    @property
    def metrics(self):
        return (
            self.tp / (self.tp + self.fp) if self.tp + self.fp else None,
            self.tp / (self.tp + self.fn) if self.tp + self.fn else None,
            2 * self.tp / (2 * self.tp + self.fp + self.fn)
            if any((self.tp, self.fp, self.fn))
            else None,
        )

    def report(self, label):
        precision, recall, f1 = (
            value if value is not None else "N/A" for value in self.metrics
        )
        return f"{label} | TP={self.tp} FP={self.fp} TN={self.tn} FN={self.fn} | precision={precision} recall={recall} F1={f1}"


def evaluate(blocks, name, title, *, intact, profile=False):
    crawl = DomainResult(domain="example.com", pages=[page("/about", blocks)])
    if not intact:
        snapshot = crawl.pages[0]
        snapshot.evidence = [
            item.model_copy(
                update={
                    "heading_hierarchy": [],
                    "section_heading": None,
                    "context_label": "",
                    "context_kind": "section",
                    "links": [],
                }
            )
            for item in snapshot.evidence
        ]
    prepared = select_evidence(crawl, 10_000)
    evidence_id = next(
        ref.id for ref in prepared.sources.values() if ref.original_id == blocks[0].id
    )
    observed = next(
        (
            item
            for item in prepared.observed_in_crawl.values()
            if item.kind == "linkedin"
        ),
        None,
    )
    record = ExtractionRecord(
        domain=crawl.domain,
        usage=UsageStats(requested_model=DEFAULT_MODEL),
        leadership=[
            ResolvedLeader(
                name=name,
                title=title,
                evidence_ids=[evidence_id],
                linkedin_url=observed.value if observed else None,
                linkedin_source=observed,
            )
        ],
    )
    verified = verify_domain(record, crawl)
    return bool(
        verified.leadership and (not profile or verified.leadership[0].linkedin_url)
    )


def test_paired_context_preservation_diagnostic():
    genuine = ceo("role", "Nia Chen", "CEO", path="/about")
    explicit = block("direct", "Nia Chen, Example's CEO, leads the company.")
    own = ceo(
        "own",
        "Nia Chen",
        explicit.text,
        path="/about",
        url="https://linkedin.com/in/nia-chen/",
    )
    different = block(
        "another-person",
        "Lee Nash leads operations.",
        headings=["Our team", "Lee Nash"],
        label="Lee Nash",
        links=[
            link(
                BASE + "/about",
                "https://linkedin.com/in/lee-nash/",
                "Lee Nash",
                "linkedin",
            )
        ],
    )
    cases = [
        # External founder and testimonial speaker are fixture ground truth, even
        # when a quoted customer description uses the same organization name.
        (
            [
                block(
                    "investor",
                    "Avery Gray, founder of Northbank, backs Example.",
                    headings=["Investors"],
                )
            ],
            "Avery Gray",
            "founder",
            False,
            False,
        ),
        (
            [
                block(
                    "quote",
                    "Lee Nash, Example's CEO, appreciates the service.",
                    headings=["Customer testimonials"],
                    label="Lee Nash",
                )
            ],
            "Lee Nash",
            "CEO",
            False,
            False,
        ),
        ([genuine], "Nia Chen", "CEO", False, True),
        ([explicit, different], "Nia Chen", "CEO", True, False),
        ([own], "Nia Chen", "CEO", True, True),
    ]
    for intact, label, expected in (
        (False, "Context removed", ConfusionMatrix(0, 1, 2, 2)),
        (True, "Context preserved", ConfusionMatrix(2, 0, 3, 0)),
    ):
        matrix = ConfusionMatrix.from_pairs(
            (truth, evaluate(blocks, name, title, intact=intact, profile=profile))
            for blocks, name, title, profile, truth in cases
        )
        assert sum(matrix) == len(cases) and matrix == expected
        print(matrix.report(label))


def test_confusion_report_keeps_false_positives_and_false_negatives_distinct():
    matrix = ConfusionMatrix.from_pairs(
        [
            (True, True),
            (False, True),
            (False, False),
            (True, False),
            (True, False),
        ]
    )
    assert matrix == (1, 1, 1, 2)
    assert matrix.metrics == pytest.approx((0.5, 1 / 3, 0.4))
    assert matrix.report("Fixture").startswith("Fixture | TP=1 FP=1 TN=1 FN=2 |")


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        ([], (None, None, None)),
        ([(False, False)], (None, None, None)),
        ([(True, False)], (None, 0.0, 0.0)),
    ],
)
def test_confusion_metrics_handle_undefined_denominators(pairs, expected):
    assert ConfusionMatrix.from_pairs(pairs).metrics == expected

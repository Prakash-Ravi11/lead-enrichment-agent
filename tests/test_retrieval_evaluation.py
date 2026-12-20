import pytest

from benchmarks.evaluate import macro, metrics, pool, score_cell, stage_rate


def reference(field, key, **values):
    return {
        "id": key,
        "field": field,
        "eligibility": "provisional",
        "availability": "captured",
        **values,
    }


def prediction(field, text, **values):
    return {"field": field, "text": text, **values}


def test_metrics_and_denominators():
    result = metrics(3, 1, 2)
    assert result["precision"] == pytest.approx(3 / 4)
    assert result["recall"] == pytest.approx(3 / 5)
    assert result["f1"] == pytest.approx(6 / 9)
    assert result["judged_prediction_n"] == 4
    assert result["reference_n"] == 5
    assert result["f1_denominator"] == 9


@pytest.mark.parametrize(
    ("references", "predictions", "expected"),
    [
        ([], [], (None, None, None)),
        ([reference("audience", "developers")], [], (None, 0, 0)),
        (
            [],
            [prediction("audience", "Some statistic", judgment="irrelevant")],
            (0, None, 0),
        ),
        (
            [],
            [prediction("email", "unknown", email="unknown@example.com")],
            (None, None, None),
        ),
    ],
)
def test_empty_sets(references, predictions, expected):
    field = (references or predictions or [{"field": "audience"}])[0]["field"]
    result = score_cell(references, predictions, "captured", field=field)
    assert (result["precision"], result["recall"], result["f1"]) == expected


def test_repeated_atoms_do_not_add_true_or_false_positives():
    refs = [reference("overview", "workspace")]
    preds = [
        prediction("overview", "Workspace", reference_id="workspace"),
        prediction("overview", "Shared workspace", reference_id="workspace"),
        prediction("overview", "Wrong claim", judgment="incorrect"),
        prediction("overview", "Wrong claim!", judgment="incorrect"),
    ]
    result = score_cell(refs, preds, "captured", field="overview")
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 0)
    assert result["audit"]["duplicate"] == 2


def test_ambiguous_and_website_only_labels_do_not_count_as_errors():
    refs = [
        reference(
            "email",
            "sponsor",
            eligibility="ambiguous",
            email="sponsor@example.com",
            contact_type="specialist",
        ),
        reference(
            "email",
            "hello",
            availability="website_only",
            email="hello@example.com",
            contact_type="general",
        ),
    ]
    preds = [
        prediction("email", "Sponsor", email="sponsor@example.com"),
        prediction("email", "Hello", email=" HELLO@example.com "),
        prediction("email", "Unconfirmed", email="unknown@example.com"),
    ]
    captured = score_cell(refs, preds, "captured", field="email")
    website = score_cell(refs, preds, "website", field="email")
    assert (captured["tp"], captured["fp"], captured["fn"]) == (0, 0, 0)
    assert captured["unjudged_predictions"] == 3
    assert website["audit"] == {"ambiguous": 1, "unjudged": 1}
    assert website["contacts_by_type"]["general"] == {
        "reference_n": 1,
        "tp": 1,
        "fn": 0,
    }


def test_person_and_title_normalization_preserves_atomic_roles():
    refs = [
        reference("leadership", "ceo", person="Ana O’Néill", role="CEO"),
        reference("leadership", "cofounder", person="Ana O’Néill", role="Co-founder"),
        reference("leadership", "cto", person="Ana O’Néill", role="CTO"),
    ]
    preds = [
        prediction(
            "leadership",
            "ANA ONEILL",
            person="ANA ONEILL",
            role="Chief Executive Officer & co‑founder",
        ),
        prediction("leadership", "Ana O'Neill", person="Ana O'Neill", role="CEO"),
    ]
    result = score_cell(refs, preds, "captured", field="leadership")
    assert (result["tp"], result["fn"]) == (2, 1)
    assert result["audit"] == {"duplicate": 1}


def test_profile_requires_observed_url_and_matching_person():
    refs = [
        reference(
            "linkedin",
            "profile",
            person="Jo Example",
            profile_url="https://in.linkedin.com/in/jo-example/",
        )
    ]
    preds = [
        prediction(
            "linkedin",
            "Wrong person",
            person="Sam Example",
            profile_url="https://www.linkedin.com/in/jo-example",
        ),
        prediction(
            "linkedin",
            "Correct observed profile",
            person="Jo Example",
            profile_url="https://www.linkedin.com/in/jo-example?trk=public",
        ),
    ]
    result = score_cell(refs, preds, "captured", field="linkedin")
    assert result["tp"] == 1
    assert result["unjudged_predictions"] == 1


def test_micro_weights_counts_and_macro_ignores_undefined_denominators():
    cells = [metrics(8, 2, 2), metrics(1, 0, 4), metrics(0, 0, 0)]
    for cell in cells:
        cell.update(
            atomic_predictions=0, unjudged_predictions=0, ambiguous_references=0
        )
    micro = pool(cells)
    overall = macro(cells)
    assert micro["precision"] == pytest.approx(9 / 11)
    assert micro["recall"] == pytest.approx(9 / 15)
    assert micro["f1"] == pytest.approx(18 / 26)
    assert overall["precision"] == {"value": 0.9, "denominator": 2}
    assert overall["recall"] == {"value": 0.5, "denominator": 2}
    assert overall["f1"]["value"] == pytest.approx((0.8 + 1 / 3) / 2)


def test_duplicate_references_are_rejected():
    refs = [
        reference("email", "one", email="public@example.com"),
        reference("email", "two", email="PUBLIC@example.com"),
    ]
    with pytest.raises(ValueError, match="duplicate reference"):
        score_cell(refs, [], "captured", field="email")


def test_stage_rate_keeps_unknowns_out_of_measured_denominator():
    assert stage_rate([True, False, None], "eligible facts") == {
        "yes": 1,
        "no": 1,
        "unknown": 1,
        "eligible_n": 3,
        "denominator": "eligible facts",
        "rate_among_known": 0.5,
    }

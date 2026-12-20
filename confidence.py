"""Compute supported field coverage independently of evidence evaluation."""

from fractions import Fraction

from pydantic import BaseModel, ConfigDict


class Component(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: float
    reason: str
    weight: float = 0.20


class ConfidenceBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overview: Component
    audience: Component
    emails: Component
    leadership: Component
    linkedin: Component


def score_coverage(
    *,
    overview_sentences: int,
    audience: bool,
    public_email: bool,
    leaders: int,
    profiles: int,
) -> tuple[float, ConfidenceBreakdown]:
    if not 0 <= overview_sentences <= 2 or not 0 <= profiles <= leaders:
        raise ValueError(
            "Invalid counts of verified overview sentences or personal profiles"
        )
    profile_ratio = Fraction(profiles, leaders) if leaders else Fraction(0)
    components = ConfidenceBreakdown(
        overview=Component(
            score=overview_sentences / 2,
            reason=f"{overview_sentences} of 2 overview sentences supported",
        ),
        audience=Component(
            score=float(audience),
            reason="Audience supported" if audience else "Audience unresolved",
        ),
        emails=Component(
            score=float(public_email),
            reason="Observed public email supported"
            if public_email
            else "No supported public email",
        ),
        leadership=Component(
            score=float(leaders > 0),
            reason=f"{leaders} accepted person-role relationships",
        ),
        linkedin=Component(
            score=float(profile_ratio),
            reason=f"{profiles} of {leaders} accepted leaders have corroborated personal profiles"
            if leaders
            else "No accepted leader to associate with a profile",
        ),
    )
    total = (
        Fraction(overview_sentences, 2)
        + audience
        + public_email
        + (leaders > 0)
        + profile_ratio
    ) / 5
    return float(round(total, 4)), components

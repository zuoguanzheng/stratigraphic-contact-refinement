"""Exact, hand-written frozen-score illustration; no fitting or data input."""
from dataclasses import dataclass
from fractions import Fraction as F
import json

RADII = (F(1, 4), F(1, 2), F(1))


@dataclass(frozen=True)
class Fixture:
    support: tuple
    legal: tuple
    posterior: tuple
    no_match: F
    boundary: tuple
    reference: F
    origin: F = F(0)

    def __post_init__(self):
        if (not self.support or self.support != tuple(sorted(set(self.support)))
                or not self.legal or self.legal != tuple(sorted(set(self.legal)))
                or not set(self.legal) <= set(self.support) or self.origin not in self.legal):
            raise ValueError("invalid support or legal centres")
        for vector in (self.posterior, self.boundary):
            if len(vector) != len(self.support) or any(x < 0 for x in vector):
                raise ValueError("invalid frozen score vector")
        if self.no_match < 0 or sum(self.posterior) + self.no_match != 1:
            raise ValueError("posterior and no-match must sum to one")
        if sum(self.boundary) <= 0 or any(x > 1 for x in self.boundary):
            raise ValueError("invalid boundary responses")
        if len(self.legal) < 2:
            raise ValueError("fixture requires a compulsory move")


def fixture():
    # Entirely invented offsets, probabilities, responses and reference.
    return Fixture(tuple(F(k, 4) for k in range(-4, 5)),
                   tuple(F(k, 4) for k in range(-2, 3)),
                   tuple(F(k, 100) for k in (3, 5, 8, 21, 3, 10, 18, 12, 10)),
                   F(1, 10),
                   tuple(F(k, 100) for k in (2, 4, 12, 8, 3, 15, 30, 16, 10)),
                   F(-1, 4))


def window_scores(data, rule, radius):
    """Inclusive windows intersect the existing support; no new mass is inferred."""
    radius = F(radius)
    if radius < 0:
        raise ValueError("negative radius")
    if rule == "WIN":
        mass = data.posterior  # unconditional; no-match receives no credit
    elif rule == "BOX":
        total = sum(data.boundary)
        mass = tuple(x / total for x in data.boundary)
    else:
        raise ValueError("expected WIN or BOX")
    return {c: sum((p for d, p in zip(data.support, mass) if abs(d-c) <= radius), F(0))
            for c in data.legal if c != data.origin}


def choose(data, rule, radius):
    scores = window_scores(data, rule, radius)
    # Regular grid: row displacement and physical displacement order agree.
    return min(scores, key=lambda c: (-scores[c], abs(c-data.origin), c))


def example():
    data = fixture()
    rows = []
    for rule in ("WIN", "BOX"):
        for radius in RADII:
            chosen = choose(data, rule, radius)
            scores = window_scores(data, rule, radius)
            for tolerance in RADII:
                rows.append({"rule": rule, "window_radius_m": str(radius),
                             "scoring_tolerance_m": str(tolerance),
                             "chosen_offset_m": str(chosen),
                             "window_score": str(scores[chosen]),
                             "absolute_error_m": str(abs(chosen-data.reference)),
                             "hit": abs(chosen-data.reference) <= tolerance,
                             "window_truncated": chosen-radius < data.support[0]
                             or chosen+radius > data.support[-1]})
    return {"scope": "entirely artificial frozen scores; one contact; no field or P11 reproduction",
            "support_m": [str(d) for d in data.support],
            "legal_including_origin_m": [str(d) for d in data.legal],
            "posterior": [str(p) for p in data.posterior],
            "no_match": str(data.no_match),
            "boundary_response": [str(b) for b in data.boundary],
            "synthetic_reference_m": str(data.reference), "rows": rows}


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))

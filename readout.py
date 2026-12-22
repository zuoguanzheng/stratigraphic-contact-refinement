"""Exact arithmetic for an illustrative local contact readout."""

import sys
sys.dont_write_bytecode = True

from dataclasses import dataclass
from fractions import Fraction
from typing import Tuple


def exact(value):
    """Interpret decimal strings and numbers as exact decimal values."""
    return value if isinstance(value, Fraction) else Fraction(str(value))


@dataclass(frozen=True)
class Contact:
    support: Tuple[Fraction, ...]
    probability: Tuple[Fraction, ...]
    legal: Tuple[Fraction, ...]
    original: Fraction
    tolerance: Fraction
    no_match: Fraction

    @classmethod
    def from_values(cls, support, probability, legal, original=0,
                    tolerance="0.5", no_match=0):
        support = tuple(exact(x) for x in support)
        probability = tuple(exact(x) for x in probability)
        legal = tuple(exact(x) for x in legal)
        original, tolerance, no_match = map(exact, (original, tolerance, no_match))
        if not support or tuple(sorted(set(support))) != support:
            raise ValueError("Support must be nonempty, unique and increasing")
        if len(probability) != len(support):
            raise ValueError("One probability per support depth is required")
        if any(p < 0 for p in probability) or no_match < 0:
            raise ValueError("Probabilities must be nonnegative")
        if sum(probability) + no_match != 1:
            raise ValueError("Position and no-match probabilities must sum exactly to one")
        if not legal or len(set(legal)) != len(legal):
            raise ValueError("Legal centres must be nonempty and unique")
        if not set(legal).issubset(support) or original not in legal:
            raise ValueError("Legal centres must be supported and include the original")
        if tolerance < 0:
            raise ValueError("Tolerance must be nonnegative")
        return cls(support, probability, tuple(sorted(legal)), original, tolerance, no_match)


def window_masses(contact):
    """Sum all supported position mass in each inclusive measured-depth window."""
    return {
        centre: sum((p for depth, p in zip(contact.support, contact.probability)
                     if abs(depth - centre) <= contact.tolerance), Fraction(0))
        for centre in contact.legal
    }


def best_nonzero(contact, rule="window"):
    """Choose a forced move, or return None when no non-original centre is legal."""
    if rule == "window":
        scores = window_masses(contact)
    elif rule == "mode":
        scores = dict(zip(contact.support, contact.probability))
    else:
        raise ValueError("Rule must be mode or window")
    choices = (c for c in contact.legal if c != contact.original)
    return min(choices, key=lambda c: (-scores[c], abs(c - contact.original), c),
               default=None)


def retain_or_move(contact, proposal, threshold="0.025"):
    """Accept a legal proposal only when its window gain strictly exceeds the threshold."""
    threshold = exact(threshold)
    if threshold < 0:
        raise ValueError("Threshold must be nonnegative")
    if proposal is None:
        return contact.original
    proposal = exact(proposal)
    if proposal not in contact.legal:
        raise ValueError("Proposal must be a legal centre")
    utility = window_masses(contact)
    gain = utility[proposal] - utility[contact.original]
    return proposal if gain > threshold else contact.original

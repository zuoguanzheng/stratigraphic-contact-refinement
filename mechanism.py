"""Linear-time mass calculation and fixed-neighbour interval diagnostics.
Only sorted local depth menus and synthetic examples are used here.
"""
from pathlib import Path
from fractions import Fraction
import json
from readout import exact

ROOT = Path(__file__).resolve().parent


def sweep(contact):
    """Return window masses in ascending order, using closed endpoints.

    Contact.from_values validates a sorted support and sorts the legal menu.
    Each pointer runs through the support at most once. Mass outside the legal
    centres remains available, and the separate no-match mass contributes zero.
    """
    depths, p = contact.support, contact.probability
    left = right = 0
    value = Fraction(0)
    for centre in contact.legal:
        while right < len(depths) and depths[right] <= centre + contact.tolerance:
            value += p[right]
            right += 1
        while left < right and depths[left] < centre - contact.tolerance:
            value -= p[left]
            left += 1
        yield centre, value


def interval_error(fixed, reference, estimate):
    """Return two equivalent evaluations of summed length error, in metres."""
    a, b = map(exact, fixed)
    top, middle, base = map(exact, reference)
    c = exact(estimate)
    if not (a < c < b and top < middle < base):
        raise ValueError("Intervals require ordered contacts")
    upper, lower = middle - top, base - middle
    u, v = a + upper, b - lower
    lo, hi = sorted((u, v))
    direct = abs(c - a - upper) + abs(b - c - lower)
    geometric = (hi - lo) + 2 * max(lo - c, c - hi, Fraction(0))
    return direct, geometric, lo, hi


def geometry_rows():
    from run_example import load_example
    from readout import best_nonzero, window_masses
    contact, _ = load_example()
    spec = json.loads((ROOT / "geometry.json").read_bytes(), parse_float=exact)
    if spec["synthetic_only"] is not True:
        raise ValueError("Synthetic input required")
    if dict(sweep(contact)) != window_masses(contact):
        raise ValueError("Closed-window checks disagree")
    fixed = spec["fixed_neighbours_m"]
    reference = spec["reference_contacts_m"]
    mode = best_nonzero(contact, "mode")
    window = best_nonzero(contact, "window")
    result = []
    for c in contact.legal:
        direct, geometric, lo, hi = interval_error(fixed, reference, c)
        if direct != geometric:
            raise ArithmeticError("Interval identity failed")
        err = abs(c - reference[1])
        result.append(dict(offset=float(c), position=float(err), length_sum=float(direct),
                           lo=float(lo), hi=float(hi), tolerance=float(contact.tolerance),
                           hit=err <= contact.tolerance, forced_legal=c != contact.original,
                           is_mode=c == mode, is_window=c == window))
    return result


if __name__ == "__main__":
    rows = geometry_rows()
    for entry in rows:
        if entry["is_mode"] or entry["is_window"]:
            print(json.dumps(entry, sort_keys=True))
    print("All window sums and interval identities agree.")

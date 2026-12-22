"""A finite, synthetic counterexample for the argument in Section 6.1.

One matching block, one directed transition, two possible reference paths.
The maximum-cardinality calculation enumerates alternatives on tiny inputs.
This intentionally is not the historical scorer.
"""
from fractions import Fraction as Q
from functools import lru_cache


def count_hits(predictions, references, tolerance=Q(1, 2)):
    """Compare independent 'any eligible match' counts and one-to-one counts."""
    if tolerance < 0:
        raise ValueError("Negative tolerance")
    choices = tuple(tuple(j for j, r in enumerate(references) if abs(y-r) <= tolerance)
                    for y in predictions)

    @lru_cache(maxsize=None)
    def best(i, taken):
        if i == len(choices):
            return 0
        keep = best(i+1, taken)
        for j in choices[i]:
            if not taken & (1 << j):
                keep = max(keep, 1 + best(i+1, taken | (1 << j)))
        return keep

    return sum(bool(group) for group in choices), best(0, 0)


def expected(predictions):
    worlds = ((Q(3, 4), (0, Q(5, 2))), (Q(1, 4), (0, Q(7, 2))))
    independent = matches = f1 = Q(0)
    for probability, reference in worlds:
        hits, paired = count_hits(predictions, reference)
        independent += probability * hits
        matches += probability * paired
        f1 += probability * 2 * paired / (len(predictions) + len(reference))
    return independent, matches, f1


def example():
    return {"overlap": expected((-Q(1, 4), Q(1, 4))),
            "separate": expected((-Q(1, 4), Q(5, 2)))}


if __name__ == "__main__":
    print("menu      naive hits    one-to-one hits     expected F1")
    for key, row in example().items():
        print(f"{key:9} {float(row[0]):6.3f}        {float(row[1]):6.3f}            {float(row[2]):6.3f}")

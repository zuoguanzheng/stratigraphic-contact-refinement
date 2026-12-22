"""Exercise the historical ranking with explicit invented budgets, without scores."""
from collections import Counter
from implementation.site_ranking import group_key, neutral_plans

CODES = ("SYNTH-A", "SYNTH-B", "SYNTH-C")
BUDGET = {(31, 0, 1, 2): 2}


def catalogue():
    return [
        {"well": name, "seed": 31, "fold": 0, "origin": row, "pair": pair,
         "rows": list(range(18, 30)) if row == 24 else [row]}
        for name in CODES
        for row, pair in ((12, (0, 1)), (24, (1, 2)), (36, (2, 3)))
    ]


def choose(sites, quota):
    """Guard the original ranker against ambiguous inputs and impossible quotas."""
    fields = {"well", "seed", "fold", "pair", "origin", "rows"}
    seen = set()
    counts = Counter()
    for item in sites:
        if set(item) != fields or item["well"] not in CODES:
            raise ValueError("Use only the score-free synthetic site schema")
        seed, fold, left, right = group_key(item)
        if (any(type(v) is not int for v in (seed, fold, left, right, item["origin"]))
                or seed != 31 or fold != 0 or not 0 <= left < 16 or not 0 <= right < 16
                or left == right):
            raise ValueError("Invalid group fields")
        key = item["well"], seed, item["origin"]
        if key in seen:
            raise ValueError("Duplicate contact")
        seen.add(key)
        rows = item["rows"]
        if (not rows or any(type(r) is not int or not 0 < r < 48 for r in rows)
                or item["origin"] not in rows or sorted(set(rows)) != list(rows)):
            raise ValueError("Invalid menu")
        if len(rows) > 1:
            counts[group_key(item)] += 1
    if set(quota) != set(counts) or any(
            type(n) is not int or n < 0 or n > counts[k] for k, n in quota.items()):
        raise ValueError("Declare one feasible integer quota for every movable group")
    indices = neutral_plans(sites, quota)
    if len(indices) != sum(quota.values()) or any(
            sum(group_key(sites[i]) == k for i in indices) != n for k, n in quota.items()):
        raise ValueError("Allocation count mismatch")
    return sorted(indices)


def example():
    sites = catalogue()
    indices = choose(sites, BUDGET)
    if indices != [1, 7]:
        raise ValueError("Site identity changed")
    return {"scope": "synthetic site list and quota, archived ranking rule",
            "sites": len(sites), "eligible": sum(len(x["rows"]) > 1 for x in sites),
            "quota": sum(BUDGET.values()), "selected_indices_in_input_order": indices,
            "selected": [[sites[i]["well"], sites[i]["origin"]] for i in indices]}

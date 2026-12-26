"""Allocate scored shifts on ordered paths. No fitting, reference labels or field data.

Run 'python -B allocation.py allocation_example.json' from the repository root.
See ALLOCATION.md for the input contract and limits of reconstruction.
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(value):
    return type(value) is int and value >= 0


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def probability(value):
    require(number(value) and 0 <= value <= 1, "expected a probability")
    return value


def shift_utility(gain, loss):
    """Gain and loss are probabilities of mutually exclusive events."""
    g, h = probability(gain), probability(loss)
    require(g + h <= 1 + 1e-9, "overlapping gain/loss events")
    return g - 2 * h


def initial_choices(md, support, legal, origin, views, primary, radius=0.5):
    """Compare the common first-pass choices and the restricted-mass control.

    Each of the three aligned views has posterior, null and box values. Weights
    are tied to seed names. The caller supplies the primary view's geometry.
    """
    z = np.asarray(md, dtype=float)
    require(z.ndim == 1 and np.isfinite(z).all() and np.all(np.diff(z) > 0), "depth order")
    for rows in (support, legal):
        require(len(rows) and all(integer(i) and 0 < i < len(z) for i in rows)
                and list(rows) == sorted(set(rows)), "invalid grid rows")
    require(origin in legal and set(legal) <= set(support) and number(radius)
            and radius >= 0, "inconsistent grid or radius")
    require(set(views) == {"31", "32", "33"} and primary in views, "unaligned views")
    a = 0.50 if primary == "31" else 0.25
    p, b = np.zeros(len(support)), np.zeros(len(support))
    for name in sorted(views):
        x = views[name]
        y, u = (np.asarray(x[k], dtype=float) for k in ("posterior", "box"))
        require(y.shape == u.shape == p.shape and np.isfinite(y).all() and np.isfinite(u).all()
                and np.min(y) >= 0 and np.min(u) >= 0 and np.max(u) <= 1
                and u.sum() > 0 and abs(y.sum() + probability(x["null"]) - 1) <= 2e-6,
                "invalid probability or boundary profile")
        weight = a if name == primary else (1 - a) / 2
        p += weight * y
        b += weight * (u / u.sum())
    loc = z[list(support)]
    eligible = np.isin(support, legal)
    scores = {}
    for c in legal:
        ix = abs(loc - z[c]) <= radius
        scores[c] = {"WIN": math.fsum(p[ix]), "MAP": float(p[list(support).index(c)]),
                     "BOX": math.fsum(b[ix]), "restricted": math.fsum(p[ix & eligible])}
    other = [c for c in legal if c != origin]
    best = {rule: min(other, key=lambda c: (-scores[c][rule], abs(c-origin), c))
            if other else origin for rule in scores[origin]}
    move = scores[best["WIN"]]["WIN"] > scores[origin]["WIN"]
    return {"selected": move, "alternatives": best, "scores": scores,
            "initial_pass": {k: row if move else origin for k, row in best.items()}}


def final_utility(mass_new_only, mass_old_only, mass_old, obs_old, obs_new, prior):
    """Window contribution and prior score in the final capped pass."""
    g, h, m, old, new = map(probability, (mass_new_only, mass_old_only,
                                          mass_old, obs_old, obs_new))
    require(number(prior) and h <= m + 1e-9 and g + m <= 1 + 1e-9, "invalid window masses")
    overlap = min(old, new)
    loss = h * overlap + m * max(0, old - new)
    return (prior + overlap * g - 2 * loss) / 2


def validate(paths):
    require(isinstance(paths, dict) and paths, "missing paths")
    for key, path in paths.items():
        require(isinstance(key, str) and key and set(path) == {"rows", "cuts"}, "path fields")
        cuts, rows = path["cuts"], path["rows"]
        require(integer(rows) and rows > 0 and isinstance(cuts, list)
                and all(integer(c) for c in cuts), "bad grid")
        z = [0, *cuts, rows]
        require(all(a < b for a, b in zip(z, z[1:])), "non-positive interval")


def solve(paths, spec):
    """One optimisation on supplied, pre-screened choices. Preserve the input."""
    validate(paths)
    allowed = {"name", "candidates", "exact", "cap", "groups", "forbidden_pairs",
               "minimise_harm", "precision", "locked"}
    require(not set(spec) - allowed, "unknown allocation field")
    exact = "exact" in spec
    require(exact != ("cap" in spec), "specify exactly one of exact or cap")
    budget = spec["exact" if exact else "cap"]
    require(integer(budget), "invalid budget")
    nd = spec.get("precision")
    require(nd is None or (integer(nd) and nd <= 8), "invalid precision")
    locked = set()
    for key, i in spec.get("locked", []):
        require(key in paths and integer(i) and i < len(paths[key]["cuts"]), "invalid lock")
        locked.add((key, i))
    options = spec["candidates"]
    require(isinstance(options, list), "candidates must be a list")
    by_origin, by_id = defaultdict(list), {}
    scores, harm = [], []
    for j, x in enumerate(options):
        require(set(x) <= {"id", "path", "index", "from", "to", "utility", "harm"}, "candidate fields")
        key, i, name = x["path"], x["index"], x["id"]
        require(key in paths and integer(i) and i < len(paths[key]["cuts"]), "unknown contact")
        path = paths[key]
        require(integer(x["from"]) and path["cuts"][i] == x["from"], "stale origin")
        require(integer(x["to"]) and 0 < x["to"] < path["rows"] and x["to"] != x["from"],
                "invalid destination")
        require(isinstance(name, str) and name and name not in by_id, "duplicate or empty identifier")
        require(number(x["utility"]), "invalid utility")
        require(not spec.get("minimise_harm") or "harm" in x, "missing harm")
        require(number(x.get("harm", 0)) and x.get("harm", 0) >= 0, "invalid harm")
        by_origin[key, i].append(j)
        by_id[name] = j
        scores.append(round(x["utility"] * 10**nd) if nd is not None else x["utility"])
        harm.append(x.get("harm", 0))
    bounds, cols, vals, rows = [], [], [], []

    def constraint(coef, lo, hi):
        require(lo <= hi, "invalid limits")
        if not coef:
            require(lo <= 0 <= hi, "infeasible empty constraint")
            return
        for j, v in coef.items():
            rows.append(len(bounds))
            cols.append(j)
            vals.append(v)
        bounds.append((lo, hi))

    n = len(options)
    constraint(dict.fromkeys(range(n), 1), budget if exact else 0, budget)
    upper = np.ones(n)
    for origin, group in by_origin.items():
        constraint(dict.fromkeys(group, 1), 0, 1)
        if origin in locked:
            upper[group] = 0
    if not exact:
        upper[np.asarray(scores) <= 0] = 0
    # Each cut is its current row plus its selected displacement, or zero displacement.
    for key, path in paths.items():
        for i, (a, b) in enumerate(zip(path["cuts"], path["cuts"][1:])):
            delta = {}
            for q, sign in ((i, 1), (i + 1, -1)):
                for j in by_origin.get((key, q), []):
                    delta[j] = sign * (options[j]["to"] - options[j]["from"])
            constraint(delta, -np.inf, b - a - 1)
    for a, b in spec.get("forbidden_pairs", []):
        require(a != b and a in by_id and b in by_id, "invalid conflict")
        constraint({by_id[a]: 1, by_id[b]: 1}, 0, 1)
    for group in spec.get("groups", []):
        require(set(group) <= {"ids", "weights", "min", "max"}, "group fields")
        names = group["ids"]
        weights = group.get("weights", [1] * len(names))
        require(len(names) == len(set(names)) == len(weights)
                and all(name in by_id for name in names) and all(number(v) for v in weights),
                "bad group members or weights")
        require(("min" in group or "max" in group)
                and all(number(group[k]) for k in ("min", "max") if k in group), "bad group bounds")
        constraint({by_id[k]: v for k, v in zip(names, weights)},
                   group.get("min", -np.inf), group.get("max", np.inf))

    def optimise(cost):
        if n == 0:
            return np.empty(0, dtype=int)
        matrix = coo_matrix((vals, (rows, cols)), shape=(len(bounds), n)).tocsr()
        lo, hi = np.array(bounds, dtype=float).T
        res = milp(np.array(cost), integrality=np.ones(n), bounds=Bounds(np.zeros(n), upper),
                   constraints=LinearConstraint(matrix, lo, hi), options={"mip_rel_gap": 0.0})
        require(res.success and res.status == 0, "allocation failed: " + res.message)
        chosen = np.rint(res.x).astype(int)
        actual = matrix @ chosen
        require(np.allclose(res.x, chosen, atol=1e-6, rtol=0) and np.all(chosen >= 0)
                and np.all(chosen <= upper) and np.all(actual >= lo - 1e-7)
                and np.all(actual <= hi + 1e-7), "invalid allocation returned")
        return chosen

    choice = optimise(-np.asarray(scores, dtype=float))
    if spec.get("minimise_harm") and n:
        require(nd is not None, "secondary objective requires integer-scaled utility")
        best = sum(scores[j] for j in np.flatnonzero(choice))
        constraint(dict(enumerate(scores)), best, best)
        choice = optimise(harm)
    selected = [x for j, x in enumerate(options) if choice[j]]
    result = {k: {"rows": p["rows"], "cuts": p["cuts"].copy()} for k, p in paths.items()}
    for x in selected:
        result[x["path"]]["cuts"][x["index"]] = x["to"]
    validate(result)
    return result, {"name": spec.get("name", ""), "selected": [x["id"] for x in selected],
                    "count": len(selected), "raw_utility": math.fsum(x["utility"] for x in selected)}


def run(job):
    require(set(job) == {"paths", "passes"} and isinstance(job["passes"], list), "job fields")
    paths = job["paths"]
    validate(paths)
    audit = []
    for stage in job["passes"]:
        paths, detail = solve(paths, stage)
        audit.append(detail)
    return {"paths": paths, "audit": audit}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -B allocation.py allocation_example.json")
    try:
        job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        print(json.dumps(run(job), indent=2, allow_nan=False))
    except (KeyError, IndexError, TypeError, ValueError, OSError) as e:
        raise SystemExit(f"Allocation stopped: {e}")

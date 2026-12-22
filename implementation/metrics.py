"""Pure, whole-well H scoring of already admitted, frozen native paths.

``score(md, truth, paths)`` returns JSON-safe data with this exact schema::

    {"truth": [[run, from_layer, to_layer, native_row], ...],
     "thin": [[upper_truth_index, lower_truth_index], ...],
     "arms": {arm: {"pred": int, "pred_rows": [native_row, ...],
                    "hits": {"025": [[truth_index, predicted_native_row], ...],
                             "050": [...], "100": [...]},
                    "complete": {"025": [thin_index, ...],
                                 "050": [...], "100": [...]}}}}

Truth and prediction event order is native row order. Thin indices address the
shared ``thin`` list. Each arm has its own observable prediction denominator.
Unknown truth (-100) and native MD gaps >0.5 m break observable runs. Matching
is the official maximum-cardinality/minimum-residual assignment at 0.25/0.5/1 m;
an independent ordered DP checks each run/directed-pair maximum cardinality.
Tied official assignments retain their original identities.

The H thin definition is strict actual along-well MD length <2 m, consecutive
forward named contacts, unique directed pairs in their run, and both endpoints
matched to consecutive, uniquely named predicted contacts. No files, datasets,
cohort admission, inference, training, or persistent caches are accessed here.
The caller is responsible for the fixed514 original fold/half-fold seed31/32/33
admission, prediction sealing, and the retained-well cohort policy.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy

import numpy as np

from .interfaces import extract_interfaces, match_interfaces


TOLERANCES = (("025", .25), ("050", .5), ("100", 1.))


def _need(condition, message):
    if not condition:
        raise AssertionError("metrics201: " + message)


def _index(events):
    groups = defaultdict(list)
    for i, event in enumerate(events):
        groups[event.run, event.from_layer, event.to_layer].append(i)
    return groups


def _adjacent(events, index):
    # Exact H definition from presubmit metrics/scoring.py, without importing
    # the retained123 entry point or relaxing its named/unique contact rule.
    return {
        i: i + 1
        for i, (a, b) in enumerate(zip(events, events[1:]))
        if (a.run == b.run and a.to_layer == b.from_layer
            and a.to_layer == a.from_layer + 1
            and b.to_layer == b.from_layer + 1
            and len(index[a.run, a.from_layer, a.to_layer]) == 1
            and len(index[b.run, b.from_layer, b.to_layer]) == 1)
    }


def _maximum_count(a, b, tolerance):
    """Independent 1-D matching DP, with one memory row and no solver calls.

    Sorted depths and absolute-distance tolerance allow any crossing feasible
    pair to be uncrossed without losing feasibility. Thus this ordered DP also
    gives the unrestricted bipartite maximum cardinality (as in matchcheck190).
    It deliberately does not choose the official tied matching identities.
    """
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b, 1):
            best = max(previous[j], current[j - 1])
            if abs(x - y) <= tolerance:
                best = max(best, previous[j - 1] + 1)
            current.append(best)
        previous = current
    return previous[-1]


def _audit(events):
    identities = [(e.run, e.from_layer, e.to_layer, e.row) for e in events]
    _need(len(set(identities)) == len(identities), "duplicate event identity")
    _need(len({e.row for e in events}) == len(events), "duplicate native row")
    _need(all(a.row < b.row and a.depth < b.depth
              for a, b in zip(events, events[1:])), "native event ordering")


def _checked_matches(actual, predicted, ti, pi, tolerance):
    matches = match_interfaces(actual, predicted, tolerance)
    seen_truth, seen_pred, counts = set(), set(), defaultdict(int)
    for i, j, residual in matches:
        _need(0 <= i < len(actual) and 0 <= j < len(predicted), "match index")
        _need(i not in seen_truth and j not in seen_pred, "duplicate match identity")
        a, b = actual[i], predicted[j]
        key = (a.run, a.from_layer, a.to_layer)
        _need(key == (b.run, b.from_layer, b.to_layer), "match run/direction")
        distance = abs(a.depth - b.depth)
        _need(distance <= tolerance and residual == distance, "match residual")
        seen_truth.add(i)
        seen_pred.add(j)
        counts[key] += 1
    for key in ti.keys() | pi.keys():
        expected = _maximum_count([actual[i].depth for i in ti.get(key, ())],
                                  [predicted[j].depth for j in pi.get(key, ())],
                                  tolerance)
        _need(counts[key] == expected, "DP maximum cardinality at " + str(tolerance))
    return matches


def score(md, truth, paths):
    """Score one whole well; see module docstring for the output contract.

    ``paths`` must contain ASRF and maps nonempty arm names to aligned 1-D
    integer arrays in the fixed 16-layer domain. Inputs are never modified.
    Identical byte/dtype/shape paths share work only within this function call;
    returned arm dictionaries are independent objects.
    """
    if (not isinstance(paths, Mapping) or not paths or "ASRF" not in paths
            or any(not isinstance(arm, str) or not arm for arm in paths)):
        raise ValueError("paths requires nonempty arm names including ASRF")
    raw_md = np.asarray(md)
    if (raw_md.ndim != 1 or not np.issubdtype(raw_md.dtype, np.number)
            or np.issubdtype(raw_md.dtype, np.complexfloating)):
        raise ValueError("md requires a real numeric vector")
    actual, coverage, thin, ti = None, None, None, None
    arms, cache = {}, {}
    for arm, path in paths.items():
        path = np.asarray(path)
        # Official extraction validates every arm before local cache reuse.
        # Preserve native MD dtype: float32 gap rounding is protocol behavior.
        t, p, c = extract_interfaces(raw_md, truth, path, 16, .5)
        _audit(t)
        _audit(p)
        if actual is None:
            actual, coverage = t, c
            ti = _index(actual)
            thin = [[i, j] for i, j in _adjacent(actual, ti).items()
                    if actual[j].depth - actual[i].depth < 2.]
        _need(actual == t and coverage == c, "all arms must share truth/coverage")
        key = (path.dtype.str, path.shape, path.tobytes())
        if key in cache:
            arms[arm] = deepcopy(cache[key])
            continue
        pi = _index(p)
        adjacent = _adjacent(p, pi)
        item = {"pred": len(p), "pred_rows": [e.row for e in p],
                "hits": {}, "complete": {}}
        for label, tolerance in TOLERANCES:
            matches = _checked_matches(actual, p, ti, pi, tolerance)
            mapping = {i: j for i, j, _ in matches}
            item["hits"][label] = [[i, p[j].row] for i, j, _ in matches]
            item["complete"][label] = [k for k, (i, j) in enumerate(thin)
                if i in mapping and j in mapping
                and adjacent.get(mapping[i]) == mapping[j]]
        arms[arm] = item
        cache[key] = item
    return {"truth": [[e.run, e.from_layer, e.to_layer, e.row] for e in actual],
            "thin": thin, "arms": arms}

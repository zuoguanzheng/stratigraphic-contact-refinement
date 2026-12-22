"""Run the numerical implementation on invented, exactly representable fixtures."""
from fractions import Fraction as F
import numpy as np
from implementation import _asrf_decode, _contact_geometry as geom, decision, metrics, thin
import synthetic_rehearsal as ref
from implementation import feature_assembly


def check(value, message):
    if not value:
        raise ValueError(message)


def baseline(md):
    # Artificial logits give three boundary peaks with four distinct classes.
    initial = np.repeat(np.arange(4), [4, 12, 14, 11])
    logits = np.zeros((16, len(md)))
    logits[initial, np.arange(len(md))] = 4.
    edge = np.full((1, len(md)), -6.)
    edge[0, [4, 16, 30]] = 4.
    path = _asrf_decode.decode(logits, edge, md)
    check(np.array_equal(path, initial), "Boundary decoder")
    _, blocks = feature_assembly.build(dict(depths=md, refined=path), logits, edge)
    check([b.origin for b in blocks] == [4, 16, 30], "Initial contacts")
    middle = blocks[1]
    check(middle.values.shape == (21, 174) and middle.values.dtype == np.float32, "Feature layout")
    check(middle.support.tolist() == list(range(6, 27)) and
          middle.rows.tolist() == list(range(10, 23)), "Support partition")
    values = middle.values
    check(np.all(values[:, 70:140] == values[10, :70]), "Original-row evidence")
    check(np.all(values[:, 140:156] == np.eye(16)[1]) and
          np.all(values[:, 156:172] == np.eye(16)[2]), "Directed identity")
    check(np.array_equal(values[:, 172], md[middle.support] - md[10]) and
          np.array_equal(values[:, 173], md[22] - md[middle.support]), "Signed bounds")
    check(np.array_equal(values[:, 2], md[middle.support] - md[16]), "Feature offsets")
    return path


def signals(site):
    # The original row carries mass even though it cannot be selected.
    p = tuple(F(1, 4) if r == 10 else F(1, 8) if 18 <= r <= 22
              else F(1, 16) if r == 16 else F(0) for r in site.support)
    box = tuple(F(1, 2) if 10 <= r <= 12 else F(1, 64) for r in site.support)
    hit = tuple(F(3, 4) if r == 21 else F(1, 8) for r in site.support)
    return ref.Evidence(p, F(1, 16), box, hit)


def make_case(q, sites):
    md = np.array(q.md, dtype=float)
    raw = geom.prediction_candidates(md, q.baseline, max_shift_m=2.)
    legal = geom.execution_rows(md, q.baseline, raw)
    check(legal == {s.origin: s.legal for s in sites}, "Legal centres")
    groups = []
    for s in sites:
        lo, hi = md[s.legal[0]] - .5, md[s.legal[-1]] + .5
        support = np.flatnonzero((md >= lo) & (md <= hi) & (np.arange(len(md)) > 0))
        if len(s.legal) == 1:
            support = np.array([s.origin])
        check(tuple(support) == s.support, "Support")
        g = dict(origin=s.origin, pair=s.pair, actions=np.array(legal[s.origin]), support=support)
        if len(s.legal) > 1:
            e = signals(s)
            g.update(posterior=np.array(e.posterior, float), null=float(e.null_mass),
                     box=np.array(e.boundary, float), hit=np.array(e.direct_hit, float))
        groups.append(g)
    return dict(id=q.anonymous_id, seed=q.seed, stratum=q.geo, md=md,
                base=np.asarray(q.baseline), groups=groups)


def predict():
    depths = tuple(F(i, 8) for i in range(41))
    path = tuple(map(int, baseline(np.array(depths, float))))
    queries = [ref.SyntheticQuery("SYNTH-" + tag, "SYNTH-REGULAR", seed, depths, path)
               for seed in ref.SEEDS for tag in "ABC"]
    bank, chosen, _ = ref.roster_selection(queries)
    cases = [make_case(q, bank[q]) for q in queries]
    selected, _ = decision.allocate(cases)
    check(selected == {ref.canonical(s.key) for s in chosen} and len(selected) == 3, "Site allocation")
    results = []
    for q, case in zip(queries, cases):
        paths, audit = decision.decide(case, selected)
        sites = [s for s in chosen if s.query == q]
        by_origin = {e["origin"]: e for e in audit if e["selected"]}
        check(set(by_origin) == {s.origin for s in sites}, "Selected sites")
        for label in ref.ARMS:
            replacements = {}
            for s in sites:
                row, scores = ref.readout(s, signals(s), label)
                entry = by_origin[s.origin]
                check(row == entry["targets"][label], "Different selected centre")
                check(list(scores) == entry["rows"], "Unaligned scores")
                check(np.allclose([float(v) for v in scores.values()], entry["scores"][label],
                                  rtol=0, atol=1e-15), "Inconsistent score vector")
                replacements[s.origin] = row
            expected = ref.reconstruct(q, bank[q], replacements)
            check(tuple(paths[label]) == expected, "Different reconstructed path")
        for arm in ("WIN", "BOX"):
            protected, _ = thin.protect_thin_intervals(case["md"], paths["ASRF"], paths[arm])
            paths[arm + "_GUARD"] = protected
        for v in paths.values():
            v.setflags(write=False)
        results.append((case["md"], paths, bool(sites)))
    return results


def evaluate(results):
    # The independent reference is created only after all predictions are fixed.
    truth = np.repeat(np.arange(4), [4, 15, 11, 11])
    report = []
    for md, paths, active in results:
        scored = metrics.score(md, truth, paths)
        if not active:
            continue
        report.append({a: {"cuts": decision.cuts(paths[a]).tolist(),
                           "hits": [len(z["hits"][k]) for k in ("025", "050")],
                           "complete": [len(z["complete"][k]) for k in ("025", "050")]}
                       for a, z in scored["arms"].items()})
    check(len(report) == 3 and report[0] == report[1] == report[2], "Inconsistent synthetic paths")
    first = report[0]
    check(first["MAP"]["hits"] == [2, 2] and first["WIN"]["hits"] == [3, 3], "Scoring")
    check(first["WIN_GUARD"]["cuts"] == [4, 16, 30], "Conservative guard")
    check(first["WIN"]["cuts"] == [4, 18, 30], "Forced window action")
    return first


def edge_checks():
    # A contact straddling masked coverage or a physical gap is unobservable.
    truth = np.array([0, 0, -100, 1, 2, 3])
    md = np.array([0., .125, .25, .375, 1., 1.125])
    p = np.array([0, 0, 1, 1, 2, 3])
    z = metrics.score(md, truth, {"ASRF": p})
    check(len(z["truth"]) == z["arms"]["ASRF"]["pred"] == 1, "Coverage")
    # Two occurrences of 0 -> 1 share only one eligible reference at 0.375 m.
    md = np.arange(7) / 8
    y = np.array([0, 0, 0, 1, 1, 1, 1])
    p = np.array([0, 1, 0, 0, 1, 1, 1])
    z = metrics.score(md, y, {"ASRF": p})["arms"]["ASRF"]
    check(z["hits"]["050"] == [[0, 4]], "Minimum-error one-to-one assignment")
    # An interval exactly 2 m long is excluded from the strict thin definition.
    for gap in (15, 16):
        md = np.arange(24) / 8
        p = np.repeat([0, 1, 2], [3, gap, 21 - gap])
        z = metrics.score(md, p, {"ASRF": p})
        check(len(z["thin"]) == int(gap == 15), "Thin interval threshold")


def exercise():
    results = predict()
    report = evaluate(results)
    edge_checks()
    return {"scope": "artificial regular grid, no model or empirical claim",
            "paths_per_arm": len(results), "selected_sites_per_arm": 3, "middle_feature_shape": [21, 174],
            "reconstructed_paths_compared": len(results) * len(ref.ARMS),
            "order_of_tolerances_m": [.25, .50], "one_edited_example": report,
            "coverage_repetition_and_thin_threshold": "passed"}

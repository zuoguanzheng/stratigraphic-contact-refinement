"""Standard-library-only check of the synthetic whole_well.exercise JSON.

Usage: python -I -B run.py whole-well | python -I -B -S check_whole_well.py
No project modules, well files, learned parameters or third-party code are read.
The fixture has a single uninterrupted run and unique ordered unit identities;
therefore interface identity is its index, without a matching solver.
"""
from __future__ import annotations

import json
import math
import sys


def need(condition, message):
    if not condition:
        raise AssertionError(message)


def close(a, b, message):
    need(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), message)


def check(payload):
    need(payload["schema"] == "whole-well-v1", "unexpected schema")
    need(set(payload["arms"]) == {"ASRF", "MAP", "WIN", "BOX", "HIT", "PASS_1",
                                  "PASS_2", "WIN_GUARD", "BOX_GUARD", "PASS_2_GUARD"},
         "incomplete or unexpected set of paths")
    md = payload["md_m"]
    need(md == [500 + r/8 for r in range(172)], "synthetic MD grid")
    need(payload["unit_order"] == ["U"+str(r) for r in range(8)], "synthetic unit order")
    order = payload["unit_order"]
    truth = payload["reference"]["cut_rows"]
    arms = payload["arms"]
    need("synthetic" in payload["scope"].lower(), "not an explicitly synthetic fixture")
    need(all(isinstance(x, (int, float)) and math.isfinite(x) for x in md), "invalid MD")
    need(all(b > a and b-a <= .5 for a, b in zip(md, md[1:])), "fixture needs one continuous run")
    need(len(order) == len(set(order)) == len(truth)+1, "unique unit identity assumption")
    close(payload["tolerance_m"], .5, "tolerance must be inclusive 0.5 m")

    def rows_valid(rows):
        return (len(rows) == len(truth)
                and all(type(x) is int and 0 < x < len(md) for x in rows)
                and all(b > a for a, b in zip(rows, rows[1:])))

    need(rows_valid(truth), "invalid reference contact rows")
    need(rows_valid(arms["ASRF"]["cut_rows"]), "invalid initial contact rows")
    base = arms["ASRF"]["cut_rows"]

    def intervals(rows):
        return {order[j]: {"top_row": rows[j-1], "base_row": rows[j],
                           "length_m": md[rows[j]]-md[rows[j-1]]}
                for j in range(1, len(rows))}

    ref_intervals = intervals(truth)
    thin = [name for name, item in ref_intervals.items() if item["length_m"] < 2.]

    def hits(rows, tolerance=.5):
        return [i for i, (a, b) in enumerate(zip(truth, rows))
                if abs(md[a]-md[b]) <= tolerance]

    def complete(rows, tolerance=.5):
        matched = set(hits(rows, tolerance))
        return [order[j] for j in range(1, len(truth))
                if order[j] in thin and j-1 in matched and j in matched]

    def compare_intervals(exported, expected, description, errors=False):
        need(set(exported) == set(expected), description+" interval identities")
        for name, item in expected.items():
            got = exported[name]
            for field in ("top_row", "base_row"):
                need(got[field] == item[field], description+" "+name+" "+field)
            close(got["length_m"], item["length_m"], description+" "+name+" length")
            if errors:
                close(got["absolute_error_m"], item["absolute_error_m"],
                      description+" "+name+" absolute length error")

    reference = payload["reference"]
    need(reference["contacts"] == len(truth), "reference denominator")
    need(reference["bounded_units"] == len(truth)-1, "bounded-unit denominator")
    need(reference["thin_units"] == thin, "strict <2 m reference thin definition")
    compare_intervals(reference["intervals"], ref_intervals, "reference")
    initial = set(complete(base))
    initial_hits = set(hits(base))
    recomputed = {}
    for name, arm in arms.items():
        rows = arm["cut_rows"]
        need(rows_valid(rows), name+" invalid contact rows")
        h = hits(rows)
        expected_matches = [[i, rows[i]] for i in h]
        need(arm["matches"] == expected_matches, name+" interface identities/hits")
        need(arm["matched"] == len(h), name+" hit count")
        need(arm["gained_contacts"] == sorted(set(h)-initial_hits), name+" gained contact identities")
        need(arm["lost_contacts"] == sorted(initial_hits-set(h)), name+" lost contact identities")
        need(arm["predicted"] == len(rows), name+" prediction denominator")
        close(arm["f1"], 2*len(h)/(len(truth)+len(rows)), name+" F1")
        units = intervals(rows)
        for unit, values in units.items():
            values["absolute_error_m"] = abs(values["length_m"]-ref_intervals[unit]["length_m"])
        compare_intervals(arm["intervals"], units, name, errors=True)
        mae = math.fsum(item["absolute_error_m"] for item in units.values())/len(units)
        close(arm["interval_mae_m"], mae, name+" length MAE")
        c = complete(rows)
        need(arm["complete"] == c, name+" complete thin identities")
        for field, selected in (("retained", set(c) & initial),
                                ("recovered", set(c)-initial),
                                ("lost", initial-set(c))):
            need(arm[field] == [unit for unit in thin if unit in selected], name+" "+field)
        recomputed[name] = {"contact_abs_errors_m": [abs(md[a]-md[b]) for a, b in zip(truth, rows)],
                            "hits_050": h, "interval_abs_errors_m": {
                                unit: item["absolute_error_m"] for unit, item in units.items()},
                            "interval_mae_m": mae, "complete": c,
                            "retained": arm["retained"], "lost": arm["lost"],
                            "gained_contacts": arm["gained_contacts"],
                            "lost_contacts": arm["lost_contacts"]}

    # Independent checks of the compulsory arms and their complete score vectors.
    fixed = payload["audit"]["fixed_contacts"]
    need([g["origin"] for g in fixed] == base, "fixed menus not attached to ASRF contacts")
    eligible = {i for i, g in enumerate(fixed) if len(g["actions"]) > 1}
    need(eligible == set(range(1, 6)), "movable contacts in this fixture")
    for i, group in enumerate(fixed):
        need(group["selected"] is (i in eligible), "fixed selection")
        need(group["pair"] == [i, i+1], "fixed menu unit pair")
        actions, support = group["actions"], group["support"]
        need(actions == sorted(set(actions)) and support == sorted(set(support)), "unordered menu")
        need(base[i] in actions and set(actions) <= set(support), "invalid origin/action support")
        need(all(type(r) is int and 0 < r < len(md) for r in support), "invalid support rows")
        if not group["selected"]:
            need(all(arms[a]["cut_rows"][i] == base[i] for a in ("MAP", "WIN", "BOX", "HIT")),
                 "unselected compulsory move")
            continue
        p, box, hit = group["posterior"], group["box"], group["hit"]
        need(all(len(v) == len(support) for v in (p, box, hit)), "fixed response alignment")
        need(all(math.isfinite(v) and 0 <= v <= 1 for values in (p, box, hit) for v in values),
             "fixed response range")
        need(abs(math.fsum(p)+group["null"]-1) < 2e-6, "posterior/null normalization")
        candidates = [r for r in actions if r != base[i]]
        need(candidates == group["rows"], "compulsory non-origin candidates")
        for rule in ("MAP", "WIN", "BOX", "HIT"):
            scores = []
            for row in candidates:
                ix = support.index(row)
                window = [k for k, s in enumerate(support) if abs(md[s]-md[row]) <= .5]
                score = {"MAP": p[ix], "WIN": math.fsum(p[k] for k in window),
                         "BOX": math.fsum(box[k] for k in window)/math.fsum(box),
                         "HIT": hit[ix]}[rule]
                scores.append(score)
            need(len(scores) == len(group["scores"][rule]), "fixed score length")
            for expected, exported in zip(scores, group["scores"][rule]):
                close(expected, exported, "fixed "+rule+" score")
            best = min(range(len(candidates)), key=lambda k: (-scores[k], abs(candidates[k]-base[i]), candidates[k]))
            need(group["targets"][rule] == candidates[best] == arms[rule]["cut_rows"][i],
                 "fixed "+rule+" winner/path")

    # Check each round against its incoming state and budget, without project code.
    current, used = list(base), set()
    rounds = payload["audit"]["selective_rounds"]
    need(len(rounds) == 2, "expected exactly two illustrative rounds")
    for turn, entry in enumerate(rounds, 1):
        offers = entry["offers"]
        budget = entry["budget"]
        need(type(budget) is int and budget == (2, 1)[turn-1], "invalid round budget")
        need(offers == sorted(offers, key=lambda o: (-o["gain"], o["contact"])), "offer priority ordering")
        seen, selected = set(), []
        outgoing = list(current)
        for offer in offers:
            index = offer["contact"]
            need(type(index) is int and 0 <= index < len(current) and index not in seen, "round contact identity")
            need(index not in used and offer["origin"] == current[index], "reused contact/stale origin")
            need(offer["pair"] == [index, index+1], "round unit identity")
            seen.add(index)
            target = offer["target"]
            allowed, support = offer["allowed_rows"], offer["support_rows"]
            need(target != current[index] and target in allowed and current[index] in allowed,
                 "round target/origin eligibility")
            need(allowed == sorted(set(allowed)) and support == sorted(set(support)), "round menu ordering")
            need(set(allowed) <= set(support) and all(type(r) is int and 0 < r < len(md) for r in support),
                 "round support")
            close(offer["gain"], offer["move_mass"]-offer["keep_mass"], "gain arithmetic")
            posterior = offer["posterior"]
            if turn == 1:
                need(support == fixed[index]["support"] and allowed == fixed[index]["actions"],
                     "first-round menu differs from fixed menu")
                need(posterior == fixed[index]["posterior"] and offer["null"] == fixed[index]["null"],
                     "first-round scores differ from fixed scores")
            need(len(posterior) == len(support) and all(math.isfinite(p) and 0 <= p <= 1 for p in posterior),
                 "round posterior alignment/range")
            need(0 <= offer["null"] <= 1 and abs(math.fsum(posterior)+offer["null"]-1) < 2e-6,
                     "round posterior/null normalization")
            def mass(row):
                return math.fsum(p for r, p in zip(support, posterior) if abs(md[r]-md[row]) <= .5)
            close(offer["keep_mass"], mass(current[index]), "round keep mass")
            close(offer["move_mass"], mass(target), "round move mass")
            best = min((r for r in allowed if r != current[index]),
                       key=lambda r: (-mass(r), abs(r-current[index]), r))
            need(target == best, "round WIN target")
            accepted = offer["gain"] > 0 and len(selected) < budget
            need(offer["accepted"] is accepted, "round gain/budget acceptance")
            if accepted:
                selected.append(index)
                outgoing[index] = target
        need(seen == eligible-used, "missing or extraneous round offer")
        need(rows_valid(outgoing), "round cuts collide")
        need(entry["cut_rows"] == outgoing == arms["PASS_"+str(turn)]["cut_rows"], "round update/path")
        used.update(selected)
        current = outgoing

    restorations = payload["audit"]["restored_contact_indices"]
    for rule in ("WIN", "BOX", "PASS_2"):
        proposal, guarded = arms[rule]["cut_rows"], arms[rule+"_GUARD"]["cut_rows"]
        restored = [i for i, (p, g) in enumerate(zip(proposal, guarded)) if p != g]
        need(restorations[rule] == restored, rule+" restoration ledger")
        need(all(g in (p, b) for p, g, b in zip(proposal, guarded, base)), rule+" guard invented a cut")
        need(all(guarded[i] == base[i] for i in restored), rule+" guard did not restore original row")
        need(initial <= set(complete(guarded)), rule+" guard lost an initially complete thin interval")
        # Stronger fixture-only check: exhaust all possible initially matched thin
        # truth endpoints on this MD grid, at both supported guard tolerances.
        for tolerance in (.25, .5):
            for i in range(len(base)-1):
                left = [r for r in range(1, len(md)) if abs(md[r]-md[base[i]]) <= tolerance]
                right = [r for r in range(1, len(md)) if abs(md[r]-md[base[i+1]]) <= tolerance]
                feasible = [(a, b) for a in left for b in right if a < b and md[b]-md[a] < 2.]
                need(all(abs(md[a]-md[guarded[i]]) <= tolerance
                         and abs(md[b]-md[guarded[i+1]]) <= tolerance for a, b in feasible),
                     rule+" guard fails possible original thin interval at "+str(tolerance))
    return {"status": "PASS", "source": "synthetic JSON only; standard library; independent formulas",
            "reference_thin_units": thin, "arms": recomputed,
            "rounds_checked": len(rounds), "guard_checks": "actual restoration ledger and exhaustive fixture-grid retention at 0.25/0.50 m",
            "scope": "Unique contact pairs on this synthetic grid. No network inference or field estimates."}


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Pipe the whole-well JSON to standard input.")
    result = check(json.load(sys.stdin))
    print(json.dumps(result, indent=2, allow_nan=False))

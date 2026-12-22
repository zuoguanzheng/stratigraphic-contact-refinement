"""CAGEO-P203-PLAN-v1: standard-library, built-in synthetic site rehearsal only.

No model, labels, data loader, real-record CLI, evaluation or authority to execute.
Exact rationals illustrate definitions, not historical floating-point parity.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
import hashlib
import json
import sys

PROTOCOL = "CAGEO-P203-PLAN-v1"
SEEDS = (31, 32, 33)
RHO = F(1, 3)  # Explicit prospective design convention; never estimated.
ARMS = ("MAP", "WIN", "BOX", "HIT")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def quota(n, rho=RHO):
    """floor(n*rho+1/2), exact rational half-up (including tiny strata)."""
    if type(n) is not int or n < 0 or not isinstance(rho, F) or not 0 <= rho <= 1:
        raise ValueError("invalid exact quota")
    x = n * rho
    return (2*x.numerator+x.denominator)//(2*x.denominator)


@dataclass(frozen=True)
class SyntheticQuery:
    anonymous_id: str
    geo: str
    seed: int
    md: tuple
    baseline: tuple

    def validate(self):
        if (not isinstance(self.anonymous_id, str) or not self.anonymous_id.startswith("SYNTH-")
                or not isinstance(self.geo, str) or not self.geo.startswith("SYNTH-")):
            raise ValueError("synthetic identifiers required; this is not a real-data interface")
        if type(self.seed) is not int or self.seed not in SEEDS or len(self.md) != len(self.baseline) or not self.md:
            raise ValueError("invalid synthetic query")
        if any(not isinstance(d, F) for d in self.md):
            raise ValueError("depths must be exact rationals from literal decimal strings")
        if any(b <= a for a, b in zip(self.md, self.md[1:])):
            raise ValueError("native measured depths must strictly increase")
        if any(type(c) is not int or not 0 <= c < 16 for c in self.baseline):
            raise ValueError("synthetic original path requires 16-class identifiers")


@dataclass(frozen=True)
class Site:
    query: SyntheticQuery
    origin: int
    pair: tuple
    legal: tuple
    support: tuple
    physical_run: tuple  # Half-open sample interval; its first row is not a contact.

    @property
    def group(self):
        return self.query.geo, self.query.seed, self.pair

    @property
    def key(self):
        # Arrays avoid separators/escaping ambiguities; pair and geo are explicit.
        return [PROTOCOL, self.query.anonymous_id, self.query.seed,
                self.origin, self.query.geo, list(self.pair)]


def runs(md, max_gap):
    starts = [0] + [i for i in range(1, len(md)) if md[i]-md[i-1] > max_gap]
    return tuple(zip(starts, starts[1:]+[len(md)]))


def build_sites(query):
    """Toy native geometry, mirroring documented constraints, never production parity."""
    query.validate()
    md, base = query.md, query.baseline
    execution = runs(md, F("0.1875"))
    result = []
    for start, stop in runs(md, F("0.50")):
        origins = [r for r in range(start+1, stop) if base[r-1] != base[r]]
        for index, origin in enumerate(origins):
            pair = base[origin-1], base[origin]
            lo = (md[origins[index-1]]+md[origin])/2 if index else None
            hi = (md[origin]+md[origins[index+1]])/2 if index+1 < len(origins) else None
            candidates = tuple(r for r in range(start+1, stop)
                               if abs(md[r]-md[origin]) <= 2
                               and (lo is None or md[r] >= lo)
                               and (hi is None or md[r] < hi))
            left, right = next((a, b) for a, b in execution if a <= origin < b)
            anchors = [r for r in range(left+1, right) if base[r-1] != base[r]]
            protected = origin not in anchors or origin in anchors[:1]+anchors[-1:] or pair == (14, 15)
            legal = (origin,) if protected else tuple(r for r in candidates if left < r < right)
            support = (origin,) if len(legal) == 1 else tuple(
                r for r in range(start+1, stop)
                if md[legal[0]]-F("0.50") <= md[r] <= md[legal[-1]]+F("0.50"))
            site = Site(query, origin, pair, legal, support, (start, stop))
            validate_site(site)
            result.append(site)
    return tuple(result)


def validate_site(site):
    q = site.query
    q.validate()
    start, stop = site.physical_run
    if (start, stop) not in runs(q.md, F("0.50")):
        raise ValueError("not a complete native physical run")
    if not site.legal or tuple(sorted(set(site.legal))) != site.legal or site.origin not in site.legal:
        raise ValueError("legal rows must be sorted, unique and include origin")
    if any(type(r) is not int or not start < r < stop or abs(q.md[r]-q.md[site.origin]) > 2
           for r in site.legal):
        raise ValueError("invalid native legal action")
    if (q.baseline[site.origin-1], q.baseline[site.origin]) != site.pair or site.pair[0] == site.pair[1]:
        raise ValueError("original directed identity changed")
    expected = (site.origin,) if len(site.legal) == 1 else tuple(
        r for r in range(start+1, stop)
        if q.md[site.legal[0]]-F("0.50") <= q.md[r] <= q.md[site.legal[-1]]+F("0.50"))
    if site.support != expected or not set(site.legal) <= set(site.support):
        raise ValueError("complete native support, including origin, is required")


def select_sites(sites):
    """Shared query-only neutral selection. Scores, labels and arm names absent."""
    groups = defaultdict(list)
    seen = set()
    for site in sites:
        validate_site(site)
        if site not in build_sites(site.query):
            raise ValueError("frozen synthetic candidate geometry changed before selection")
        key = canonical(site.key)
        if key in seen:
            raise ValueError("duplicate original identity")
        seen.add(key)
        if any(r != site.origin for r in site.legal):
            groups[site.group].append(site)
    selected, ledger = [], []
    for group, members in sorted(groups.items()):
        ranked = sorted(members, key=lambda s: (hashlib.sha256(canonical(s.key)).digest(), canonical(s.key)))
        k = quota(len(ranked))
        selected.extend(ranked[:k])
        ledger.append({"geo": group[0], "seed": group[1], "pair": list(group[2]),
                       "eligible": len(ranked), "quota": k,
                       "ranked_keys": [s.key for s in ranked]})
    return tuple(selected), ledger


@dataclass(frozen=True)
class Evidence:
    posterior: tuple  # In exact support-row order; raw mass, not reconditioned.
    null_mass: F
    boundary: tuple  # Already sigmoid responses: illustrative, not a network.
    direct_hit: tuple  # Already sigmoid responses: illustrative, no smoothing.


def readout(site, evidence, arm):
    validate_site(site)
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if evidence is None:
        raise ValueError("missing frozen response; no fallback or backfill")
    required = ((evidence.posterior,) if arm in ("MAP", "WIN") else
                (evidence.boundary,) if arm == "BOX" else (evidence.direct_hit,))
    if any(v is None or len(v) != len(site.support) or any(not isinstance(x, F) or not 0 <= x <= 1 for x in v)
           for v in required):
        raise ValueError("missing, nonfinite or invalid synthetic response")
    if arm in ("MAP", "WIN") and (not isinstance(evidence.null_mass, F)
            or not 0 <= evidence.null_mass <= 1 or sum(evidence.posterior)+evidence.null_mass != 1):
        raise ValueError("posterior and independent null mass must sum to one")
    if arm == "BOX" and sum(evidence.boundary) == 0:
        raise ValueError("BOX zero denominator: arm cannot be confirmed")
    values = dict(zip(site.support, required[0]))
    md = site.query.md
    scores = {}
    for a in site.legal:
        if a == site.origin:
            continue
        window = [r for r in site.support if abs(md[r]-md[a]) <= F("0.50")]
        if arm in ("MAP", "HIT"):
            scores[a] = values[a]
        else:
            scores[a] = sum(values[r] for r in window)
            if arm == "BOX":
                scores[a] /= sum(values.values())
    if not scores:
        raise ValueError("no legal nonorigin action")
    row = min(scores, key=lambda a: (-scores[a], abs(a-site.origin), a))
    return row, scores


def signature(path):
    return tuple(v for i, v in enumerate(path) if i == 0 or path[i-1] != v)


def attempt_arm(query, sites, selected, evidence_by_origin, arm):
    """No fallback was adopted in v1: failed arm has no confirmable output path."""
    if any(s.query != query or s not in sites for s in selected):
        raise ValueError("selected identity not in the frozen query")
    if len({s.origin for s in selected}) != len(selected):
        raise ValueError("duplicate selected original identity")
    try:
        replacements = {s.origin: readout(s, evidence_by_origin.get(s.origin), arm)[0]
                        for s in selected}
        path = reconstruct(query, sites, replacements)
        return {"status": "synthetic_valid", "path": list(path), "moves": len(replacements),
                "selected_origins": [s.origin for s in selected]}
    except ValueError as error:
        return {"status": "failed_not_confirmable", "path": None, "moves": None,
                "selected_origins": [s.origin for s in selected], "reason": str(error),
                "no_backfill": True, "audit_baseline_only": list(query.baseline)}


def reconstruct(query, sites, replacements):
    """Site-level toy writeback with order, legal-action and signature checks."""
    if tuple(sites) != build_sites(query):
        raise ValueError("frozen candidate geometry changed")
    if not set(replacements) <= {s.origin for s in sites}:
        raise ValueError("new interface identity")
    positions = [replacements.get(s.origin, s.origin) for s in sites]
    if any(a >= b for a, b in zip(positions, positions[1:])):
        raise ValueError("interface order changed")
    result = list(query.baseline)
    for s, row in zip(sites, positions):
        if row not in s.legal or (s.origin in replacements and row == s.origin):
            raise ValueError("selected site must move to a frozen legal nonorigin row")
        a, b = sorted((s.origin, row))
        result[a:b] = [s.pair[0] if row > s.origin else s.pair[1]]*(b-a)
    if signature(result) != signature(query.baseline):
        raise ValueError("class segment signature changed")
    if len(result) != len(query.baseline):
        raise ValueError("native row count changed")
    return tuple(result)


def fixtures():
    # Every datum is invented here. No files, actual well identities or labels.
    steps = tuple(map(F, ("0.10", "0.11", "0.12", "0.17", "0.09", "0.13")))
    md = [F("1000.00")]
    for i in range(25):
        md.append(md[-1]+steps[i % len(steps)])
    queries = []
    for seed in SEEDS:
        for name in ("A", "B", "C", "EMPTY", "TINY"):
            path = tuple(0 if r < 4 else 1 if r < 10 else 2 if r < 18 else 3 for r in range(len(md)))
            if name == "EMPTY":
                path = (0,)*len(md)  # Retain this well/seed even with no interfaces.
            geo = "SYNTH-GEO-TINY" if name == "TINY" else "SYNTH-GEO-1"
            queries.append(SyntheticQuery("SYNTH-"+name, geo, seed, tuple(md), path))
    return tuple(queries)


def fixture_evidence(site):
    n = len(site.support)
    weights = tuple(F((i*7+3) % 11+1) for i in range(n))
    total = sum(weights)+5
    return Evidence(tuple(w/total for w in weights), F(5)/total,
                    tuple(F((i*3+1) % 7+1, 10) for i in range(n)),
                    tuple(F((i*5+2) % 9+1, 10) for i in range(n)))


def roster_selection(queries):
    """Freeze all synthetic well/seed units, including those with no candidate."""
    queries = tuple(queries)
    groups = defaultdict(dict)
    for q in queries:
        q.validate()
        seeds = groups[q.anonymous_id]
        if q.seed in seeds:
            raise ValueError("duplicate well/seed")
        if seeds and (q.geo, q.md) != next(iter(seeds.values())):
            raise ValueError("stratum or native axis changed across seeds")
        seeds[q.seed] = (q.geo, q.md)
    if not groups or any(set(values) != set(SEEDS) for values in groups.values()):
        raise ValueError("complete fixed seed roster required")
    bank = {q: build_sites(q) for q in queries}
    selected, ledger = select_sites(tuple(site for rows in bank.values() for site in rows))
    return bank, selected, ledger


def example():
    queries = fixtures()
    bank, selected, groups = roster_selection(queries)
    outputs = []
    for q in queries:
        sites = bank[q]
        chosen = [s for s in selected if s.query == q]
        paths, actions = {}, []
        for arm in ARMS:
            replacements = {}
            for s in chosen:
                row, scores = readout(s, fixture_evidence(s), arm)
                replacements[s.origin] = row
                actions.append({"arm": arm, "origin": s.origin, "row": row,
                                "md_m": str(q.md[row]), "step_m": str(q.md[row]-q.md[s.origin]),
                                "scores": {str(r): str(v) for r, v in scores.items()}})
            path = reconstruct(q, sites, replacements)
            paths[arm] = {"status": "synthetic_valid", "sha256": hashlib.sha256(canonical(list(path))).hexdigest(),
                          "moves": len(replacements), "signature": list(signature(path))}
        outputs.append({"anonymous_id": q.anonymous_id, "seed": q.seed,
                        "eligible": sum(len(s.legal)>1 for s in sites),
                        "selected": len(chosen), "actions": actions, "paths": paths})
    failed_site = selected[0]
    failed = attempt_arm(failed_site.query, bank[failed_site.query], [failed_site], {}, "HIT")
    return {"protocol_id": PROTOCOL, "scope": "built-in synthetic site-level rehearsal only; no scientific results",
            "execution_approval": False, "rho": "1/3", "rho_basis": "explicit prospective design convention",
            "rho_is_not_exact_overall_rate": True,
            "seeds": list(SEEDS), "arithmetic": "exact rationals; no historical float parity claim",
            "no_reselection_or_backfill": True, "retained_well_seeds": len(queries),
            "selected_sites_shared_by_all_arms": len(selected), "groups": groups, "well_seeds": outputs,
            "separate_missing_response_rehearsal": failed}


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("No file/data arguments accepted. This prints built-in synthetic fixtures only.")
    print(json.dumps(example(), ensure_ascii=False, sort_keys=True, indent=2))

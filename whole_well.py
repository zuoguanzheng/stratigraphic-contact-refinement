"""Trace one artificial well through segmentation, placement and evaluation.

The marker channels, network coefficients and selective budget are didactic.
No field data, learned weights, training or reference-well lookup is involved.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from forward_example import dummy_backbone, dummy_head, require, responses
from implementation import _asrf_decode, decision, feature_assembly, features, metrics, thin

RADIUS = 0.50
NAMES = tuple("U" + str(k) for k in range(8))


def curves():
    """Return eight invented channels on a single uninterrupted MD axis."""
    index = np.arange(172)
    edges = (16, 44, 56, 84, 114, 124, 156)
    blocks = np.searchsorted(edges, index, side="right")
    raw = {"DEPTH": 500.0 + index / 8}
    # Seven positive marker signals, then a background block. The small
    # deterministic variation keeps the within-well IQR nonzero per channel.
    for j, (key, baseline) in enumerate(zip(
            ("GR", "AC", "DEN", "RLLD", "RLLS", "CAL", "R25"),
            (55., 80., 2.2, 12., 8., 7.5, 6.), strict=True)):
        raw[key] = baseline * (1 + 0.002 * ((index + j) % 7 - 3) + 0.12 * (blocks == j))
    raw["SP"] = (index % 3).astype(float) - 1
    raw["SP"][list(edges)] = 12.
    return raw


def backbone():
    """Reuse the ASRF architecture and extend the fixed routing to eight units."""
    model = dummy_backbone()
    model.conv_in.weight.zero_()
    for k, column in enumerate((16, 18, 20, 22, 24, 28, 30)):
        model.conv_in.weight[k, column, 0] = 1.
        model.conv_cls.weight[k, k, 0] = 2.
    model.conv_cls.bias[7] = 5.
    model.conv_in.weight[7, 26, 0] = 1.
    model.conv_bound.weight.zero_()
    model.conv_bound.weight[0, 7, 0] = 2.
    for stage in model.asb:
        for k in range(8):
            stage.conv_in.weight[k, k, 0] = 1.
            stage.conv_out.weight[k, k, 0] = 8.
    return model


def menus(md, path, cls, edge, heads):
    _, blocks = feature_assembly.build({"depths": md, "refined": path}, cls, edge)
    require(all(b.values.shape == (len(b.support), 174) for b in blocks), "Head input shape")
    return responses(blocks, md, heads)


def mass(md, group, row):
    """Score one eligible centre, including the option to stay at the origin."""
    return math.fsum(float(p) for z, p in zip(group["support"], group["posterior"], strict=True)
                     if abs(md[z] - md[row]) <= RADIUS)


def selective_round(md, path, groups, used, budget):
    """Choose positive WIN gains only, with a fresh menu and one edit per contact."""
    require(type(budget) is int and budget >= 0, "Invalid round budget")
    require([g["origin"] for g in groups] == decision.cuts(path).tolist(), "Stale menus")
    offers = []
    for index, group in enumerate(groups):
        origin = int(group["origin"])
        pair = tuple(map(int, group["pair"]))
        require(pair == (path[origin-1], path[origin]), "Stale unit pair")
        if index in used or len(group["actions"]) <= 1:
            continue
        proposals, _ = decision.readout(md, group)
        row = proposals["WIN"]
        keep = mass(md, group, origin)
        move = mass(md, group, row)
        offers.append(dict(contact=index, pair=list(pair), origin=origin, target=row,
                           keep_mass=keep, move_mass=move, gain=move-keep,
                           allowed_rows=group["actions"].tolist(),
                           posterior=group["posterior"].tolist(), null=group["null"],
                           support_rows=group["support"].tolist()))
    offers.sort(key=lambda v: (-v["gain"], v["contact"]))
    replacements = {}
    accepted = set()
    for item in offers:
        item["accepted"] = item["gain"] > 0 and len(replacements) < budget
        if item["accepted"]:
            accepted.add(item["contact"])
            replacements[item["origin"]] = item["target"]
    updated = decision.rebuild(path, replacements)
    return updated, accepted, offers


def signature(path):
    return path[np.r_[0, decision.cuts(path)]].tolist()


@dataclass(frozen=True)
class Forecast:
    md: np.ndarray
    paths: dict
    audit: dict


def freeze(a):
    # An immutable bytes owner prevents in-place mutation during evaluation.
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@torch.inference_mode()
def predict():
    """No reference argument. Complete and freeze all alternatives before scoring."""
    raw = curves()
    md = raw["DEPTH"]
    x = features.build_asrf_features(raw, quality_group="complete_curves")
    require(x.shape == (len(md), 40) and np.isfinite(x).all(), "ASRF input shape")
    with torch.random.fork_rng(devices=[]):
        net = backbone()
        heads = dummy_head(1.), dummy_head(-1.)
        cls, edge = (t[0].numpy().copy() for t in net(torch.from_numpy(x).T[None]))
        base = _asrf_decode.decode(cls, edge, md)
        require(signature(base) == list(range(8)), "Unexpected synthetic unit sequence")
        require(decision.cuts(base).tolist() == [16, 44, 56, 84, 114, 124, 156],
                "Unexpected initial contacts")
        groups = menus(md, base, cls, edge, heads)
        case = dict(id="SYNTH-W", stratum="SYNTH", seed=31, md=md, base=base, groups=groups)
        # Controlled comparison: every movable contact, same alternatives.
        selected = {decision.key(case["id"], case["stratum"], case["seed"], g)
                    for g in groups if len(g["actions"]) > 1}
        paths, fixed = decision.decide(case, selected)
        for g, item in zip(groups, fixed, strict=True):
            if item["selected"]:
                for row, score in zip(item["rows"], item["scores"]["WIN"], strict=True):
                    require(abs(mass(md, g, row) - score) < 1e-12, "Window score mismatch")
        # An illustrative two-pass selector, independent of the compulsory arms.
        # No second inference by ASRF. Its fixed logits supply fresh local features.
        path, used, rounds = base, set(), []
        for turn, budget in enumerate((2, 1), start=1):
            if turn > 1:
                groups = menus(md, path, cls, edge, heads)
            path, new, offers = selective_round(md, path, groups, used, budget)
            require(not used.intersection(new), "Contact selected twice")
            used.update(new)
            paths["PASS_" + str(turn)] = path
            rounds.append(dict(budget=budget, offers=offers, cut_rows=decision.cuts(path).tolist()))
        restorations = {}
        for arm in ("WIN", "BOX", "PASS_2"):
            guarded, restored = thin.protect_thin_intervals(md, base, paths[arm])
            paths[arm + "_GUARD"] = guarded
            restorations[arm] = restored.tolist()
        for path in paths.values():
            require(signature(path) == signature(base), "Initial unit sequence changed")
        audit = {"input": {k: raw[k].tolist() for k in features.RAW_CURVES},
                 "feature_shape": list(x.shape), "fixed_contacts": fixed,
                 "selective_rounds": rounds, "restored_contact_indices": restorations}
        return Forecast(freeze(md), {a: freeze(p) for a, p in paths.items()}, audit)


def reference():
    """Artificial evaluation picks, specified separately from the input generator."""
    return np.repeat(np.arange(8), np.diff([0, 16, 51, 58, 91, 112, 125, 156, 172]))


def lengths(md, path):
    """Fully bounded units identified by both ordered contacts, independent of hits."""
    rows = decision.cuts(path)
    labels = signature(path)
    require(len(labels) == len(set(labels)), "Fixture requires unique units")
    return {int(labels[j+1]): dict(top_row=int(a), base_row=int(b),
                                  length_m=float(md[b] - md[a]))
            for j, (a, b) in enumerate(zip(rows[:-1], rows[1:], strict=True))}


def evaluate(forecast, truth):
    """One well, one path per rule, inclusive 0.50 m, no pooling over seeds."""
    md, paths = forecast.md, forecast.paths
    require(not md.flags.writeable and all(not p.flags.writeable for p in paths.values()),
            "Predictions must be frozen before scoring")
    require(len(md) == len(truth) and np.all(np.diff(md) == 0.125), "Fixture grid required")
    require(signature(truth) == list(range(8)), "Expected U0 through U7 in order")
    for path in paths.values():
        require(signature(path) == signature(truth), "Incompatible interval identities")
    stats = metrics.score(md, truth, paths)
    nref = len(stats["truth"])
    ref = lengths(md, truth)
    initial = set(stats["arms"]["ASRF"]["complete"]["050"])
    original_hits = {index for index, _ in stats["arms"]["ASRF"]["hits"]["050"]}
    thin_names = [NAMES[stats["truth"][top][2]] for top, _ in stats["thin"]]

    def named(indices):
        return [thin_names[k] for k in sorted(indices)]

    arms = {}
    for arm, path in paths.items():
        scored = stats["arms"][arm]
        hits = scored["hits"]["050"]
        hit_ids = {index for index, _ in hits}
        complete = set(scored["complete"]["050"])
        units = lengths(md, path)
        require(units.keys() == ref.keys(), "Inconsistent interval denominator")
        for k, row in units.items():
            row["absolute_error_m"] = abs(row["length_m"] - ref[k]["length_m"])
        mae = math.fsum(row["absolute_error_m"] for row in units.values()) / len(units)
        arms[arm] = dict(cut_rows=decision.cuts(path).tolist(), predicted=scored["pred"],
                         matched=len(hits), matches=hits, f1=2*len(hits)/(nref+scored["pred"]),
                         gained_contacts=sorted(hit_ids - original_hits),
                         lost_contacts=sorted(original_hits - hit_ids),
                         interval_mae_m=mae, intervals={NAMES[k]: u for k, u in units.items()},
                         complete=named(complete), retained=named(complete & initial),
                         recovered=named(complete - initial), lost=named(initial - complete))
        if arm.endswith("_GUARD"):
            require(initial <= complete, "Guard lost an initially complete thin interval")
    return {"scope": "One synthetic well. Hand-set coefficients and quotas. No field estimates.",
            "schema": "whole-well-v1",
            "tolerance_m": RADIUS, "md_m": md.tolist(), "unit_order": list(NAMES),
            "reference": dict(cut_rows=decision.cuts(truth).tolist(), contacts=nref,
                              thin_units=thin_names, bounded_units=len(ref),
                              intervals={NAMES[k]: v for k, v in ref.items()}),
            "arms": arms, "audit": forecast.audit}


def exercise():
    forecast = predict()
    return evaluate(forecast, reference())

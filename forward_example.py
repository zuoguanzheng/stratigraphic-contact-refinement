"""Raw artificial curves through real inference classes with hand-assigned tensors.

No files, data arguments, fitted parameters, optimiser, or device selection.
The constructed signals and logits have no empirical meaning.
"""
import numpy as np
import torch

from implementation import _asrf_decode, decision, feature_assembly, features, metrics, thin
from implementation._asrf_model import ActionSegmentRefinementFramework
from implementation.contact_head import ContactHead, batch
import site_example as ranking


def require(condition, message):
    if not condition:
        raise ValueError(message)


def curves(index):
    """Four equal blocks and three pulses on an intact 0.125 m grid."""
    x = np.arange(48)
    md = 1000.0 + 10.0 * index + x / 8
    # Different baselines exercise the local transformations without field records.
    raw = {"DEPTH": md, "GR": 50.0 + index + 20.0 * (x < 12),
           "AC": 80.0 + 5.0 * ((x >= 12) & (x < 24)),
           "DEN": 2.0 + 0.25 * ((x >= 24) & (x < 36)),
           "RLLD": np.where(x >= 36, 100.0, 10.0), "RLLS": 10.0 + x / 8,
           "SP": (x % 3).astype(float) - 1, "CAL": 7.0 + (x % 5) / 4,
           "R25": 2.0 + x / 16}
    raw["SP"][[12, 24, 36]] = 12.0
    return md, raw


def dummy_backbone():
    model = ActionSegmentRefinementFramework(
        in_channel=40, n_features=64, n_classes=16, n_stages=4,
        n_layers=10, n_stages_asb=4, n_stages_brb=4)
    model.requires_grad_(False).eval()
    for tensor in model.parameters():
        tensor.zero_()
    # Zero residual branches leave a transparent route through the four stages.
    for k, column in enumerate((16, 18, 20, 22, 26)):
        model.conv_in.weight[k, column, 0] = 1.0
    for k in range(4):
        model.conv_cls.weight[k, k, 0] = 2.0
        for stage in model.asb:
            stage.conv_in.weight[k, k, 0] = 1.0
            stage.conv_out.weight[k, k, 0] = 8.0
    model.conv_bound.weight[0, 4, 0] = 2.0
    model.conv_bound.bias[0] = -4.0
    for stage in model.brb:
        stage.conv_in.weight[0, 0, 0] = 1.0
        stage.conv_out.weight[0, 0, 0] = 8.0
        stage.conv_out.bias[0] = -4.0
    return model


def dummy_head(sign):
    """Separate position and hit examples with deterministic sparse coefficients."""
    net = ContactHead().requires_grad_(False).eval()
    for tensor in net.parameters():
        tensor.zero_()
    # An origin peak and a signed offset expose different point and window choices.
    net.encoder[0].weight[0, 0] = 1.0
    net.encoder[0].weight[1, 2] = sign
    net.encoder[0].bias[2] = 1.0
    net.encoder[1].weight.fill_(1.0)
    for k in range(2):
        net.encoder[3].weight[k, k] = 0.5
        net.local[0].weight[k, k] = 1.0
    net.local[0].weight[0, 32] = 0.10
    net.local[0].weight[1, 65] = 0.10
    net.local[2].weight[0, :2] = torch.tensor([1.0, 0.5])
    net.absent[0].weight[0, 64] = 0.25
    net.absent[2].weight[0, 0] = 1.0
    return net


def responses(blocks, md, nets):
    x, valid, anchors = batch(blocks, [md] * len(blocks))
    # Identity centre/spread replace private fitted constants. Retain clipping.
    x = x.clamp(-10.0, 10.0)
    ce, direct = (net(x, valid, anchors) for net in nets)
    prob = ce.softmax(dim=1)
    hit = direct[:, :-1].sigmoid()
    require(bool(torch.all(prob[:, :-1][~valid] == 0)), "Padding acquired mass")
    require(bool(torch.all(hit[~valid] == 0)), "Padding acquired HIT responses")
    require(bool(torch.allclose(prob.sum(1), torch.ones(len(blocks)), atol=2e-6, rtol=0)),
            "Posterior plus no-match mass")
    groups = []
    for i, b in enumerate(blocks):
        n = len(b.support)
        require(int(b.support[int(anchors[i])]) == b.origin, "Anchor alignment")
        groups.append(dict(origin=b.origin, pair=b.pair, actions=b.rows.copy(),
                           support=b.support.copy(), box=b.values[:, 0].copy(),
                           posterior=prob[i, :n].numpy().copy(), null=float(prob[i, -1]),
                           hit=hit[i, :n].numpy().copy()))
    return groups


def infer(index, code, backbone, heads):
    md, raw = curves(index)
    values = features.build_asrf_features(raw, quality_group="complete_curves")
    require(values.shape == (48, 40) and np.isfinite(values).all(), "Curve encoding")
    require(np.all(values[:, 17:32:2] == 1), "Presence fields")
    cls, edge = (t[0].numpy().copy() for t in backbone(torch.from_numpy(values).T[None]))
    base = _asrf_decode.decode(cls, edge, md)
    require(np.array_equal(base, np.repeat(np.arange(4), 12)), "Backbone and decoder")
    _, blocks = feature_assembly.build({"depths": md, "refined": base}, cls, edge)
    require([b.values.shape for b in blocks] == [(1, 174), (20, 174), (1, 174)],
            "Locked and movable supports")
    groups = responses(blocks, md, heads)
    for b, g in zip(blocks, groups):
        solo, = responses([b], md, heads)
        for key in ("posterior", "hit", "null"):
            require(np.allclose(g[key], solo[key], atol=2e-6, rtol=0), "Batch mask drift")
    return dict(id=code, seed=31, stratum="SYNTH", md=md, base=base, groups=groups)


def selection(cases):
    # Recreate the historical score-free fields. The original budgets are absent.
    owners, sites = [], []
    for case in cases:
        for group in case["groups"]:
            sites.append(dict(well=case["id"], seed=case["seed"], fold=0,
                              origin=int(group["origin"]), pair=tuple(map(int, group["pair"])),
                              rows=group["actions"].tolist()))
            owners.append((case, group))
    require(sites == ranking.catalogue(), "Geometry disagrees with the score-free catalogue")
    indices = ranking.choose(sites, ranking.BUDGET)
    require(indices == ranking.example()["selected_indices_in_input_order"], "Wrong site selection")
    # The numerical routine uses its own key only as an address, never for ranking here.
    return {decision.key(c["id"], c["stratum"], c["seed"], g)
            for c, g in (owners[i] for i in indices)}


def predict():
    backbone = dummy_backbone()
    heads = dummy_head(1.0), dummy_head(-1.0)
    cases = [infer(i, name, backbone, heads) for i, name in enumerate(ranking.CODES)]
    selected = selection(cases)
    result = []
    for case in cases:
        paths, audit = decision.decide(case, selected)
        g = case["groups"][1]
        item = audit[1]
        if item["selected"]:
            # Independent scalar calculation uses physical depths on the full support.
            import math
            md = case["md"]
            for row, score in zip(item["rows"], item["scores"]["WIN"], strict=True):
                direct = math.fsum(float(p) for z, p in zip(g["support"], g["posterior"], strict=True)
                                   if abs(md[row] - md[z]) <= 0.5)
                require(abs(score - direct) < 1e-12, "Window mismatch")
            require(set(item["targets"]) == set(decision.ARMS), "Missing rule")
        else:
            require(all(np.array_equal(p, paths["ASRF"]) for p in paths.values()), "Unselected edit")
        for arm in ("BOX", "WIN"):
            paths[arm + "_GUARD"], _ = thin.protect_thin_intervals(case["md"], paths["ASRF"], paths[arm])
        for path in paths.values():
            require(np.array_equal(path[np.r_[0, decision.cuts(path)]], np.arange(4)), "Order drift")
            path.setflags(write=False)
        result.append((case, item, paths))
    return result


@torch.inference_mode()
def exercise():
    # Module constructors initialise tensors before every entry is overwritten.
    with torch.random.fork_rng(devices=[]):
        results = predict()
    # Introduce artificial reference contacts only after every path is fixed.
    reference = np.repeat(np.arange(4), [12, 15, 9, 12])
    records = []
    for case, item, paths in results:
        require(all(not path.flags.writeable for path in paths.values()), "Editable predictions")
        scored = metrics.score(case["md"], reference, paths)
        if item["selected"]:
            require(item["targets"] == {"MAP": 29, "WIN": 28, "BOX": 23, "HIT": 18},
                    "Unexpected middle rows for hand-assigned tensors")
            expected = {"ASRF": (2, 3), "MAP": (3, 3), "WIN": (3, 3), "BOX": (2, 3),
                        "HIT": (2, 2), "BOX_GUARD": (2, 3), "WIN_GUARD": (2, 3)}
            for arm, counts in expected.items():
                arm_scores = scored["arms"][arm]
                require(tuple(len(arm_scores["hits"][t]) for t in ("025", "050")) == counts,
                        "Unexpected matched counts for " + arm)
                if arm.endswith("_GUARD"):
                    require(arm_scores["pred_rows"] == [12, 24, 36], "Guard did not restore origin")
        g = case["groups"][1]
        records.append({"id": case["id"], "selected": item["selected"],
                        "support": g["support"].tolist(), "legal_including_origin": g["actions"].tolist(),
                        "no_match": float(g["null"]), "posterior": g["posterior"].tolist(),
                        "direct_hit": g["hit"].tolist(), "boundary": g["box"].tolist(),
                        "scores": item.get("scores", {}), "score_rows": item.get("rows", []),
                        "targets": item.get("targets", {}), "matching": scored})
    return {"scope": "Invented logs, quota, coefficients and reference. No field accuracy estimate.",
            "input_shape_per_log": [48, 40], "middle_features": [20, 174],
            "active_sites": sum(r["selected"] for r in records),
            "masked_batch_vs_single": "passed", "records": records}

"""Summarise locked paths by physical well. No raw logs or prediction models.

An input row is [well, seed, stratum, arm, matches, predictions, references].
The label 'stratum' is a resampling group, not a geological unit.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import numpy as np


def compare(rows, first, second, *, draws, rng_seed, confidence, within_folds):
    """Return first minus second in percentage points. Seeds share each resample."""
    if not (isinstance(draws, int) and draws > 0 and 0 < confidence < 1
            and first and second and first != second):
        raise ValueError("invalid comparison settings")
    cells, groups, refs = {}, {}, {}
    for well, seed, fold, arm, hits, pred, ref in rows:
        key = (well, seed, arm)
        if (not all(isinstance(v, str) and v for v in (well, seed, fold, arm))
                or arm not in (first, second) or key in cells
                or not all(type(v) is int and v >= 0 for v in (hits, pred, ref))
                or hits > min(pred, ref) or groups.setdefault(well, fold) != fold
                or refs.setdefault((well, seed), ref) != ref):
            raise ValueError("invalid, duplicated or incompatible count row")
        cells[key] = hits, pred, ref
    wells = sorted(groups)
    seeds = sorted({k[1] for k in cells})
    if not wells or len(cells) != 2 * len(wells) * len(seeds):
        raise ValueError("missing method or seed for at least one well")
    arr = np.array([[[cells[w, s, a] for s in seeds] for a in (first, second)] for w in wells],
                   dtype=np.float64)

    def statistic(batch):
        total = batch.sum(axis=1)
        denom = total[..., 1] + total[..., 2]
        if (denom == 0).any():
            raise ValueError("undefined pooled F1 in a sample")
        return (2 * total[..., 0] / denom).mean(axis=-1)

    by_group = defaultdict(list)
    for j, well in enumerate(wells):
        by_group[groups[well] if within_folds else "all"].append(j)
    gen = np.random.default_rng(rng_seed)
    observed = statistic(arr[None])[0]
    values = []
    for start in range(0, draws, 128):
        size = min(128, draws - start)
        idx = np.hstack([gen.choice(ix, (size, len(ix)), replace=True) for ix in by_group.values()])
        stats = statistic(arr[idx])
        values.extend((100 * (stats[:, 0] - stats[:, 1])).tolist())
    tail = (1 - confidence) / 2
    net = (arr[:, 0, :, 0] - arr[:, 1, :, 0]).sum(axis=1)
    return {"contrast": [first, second], "wells": len(wells), "seeds": seeds,
            "mean_pooled_F1": observed.tolist(), "difference_pp": float(100 * (observed[0] - observed[1])),
            "net_matches_by_well_sign": {k: int(v.sum()) for k, v in
                    [("gain", net > 0), ("loss", net < 0), ("tie", net == 0)]},
            "confidence": confidence, "interval_pp": np.quantile(values, [tail, 1-tail], method="linear").tolist(),
            "draws": draws, "within_folds": within_folds, "rng_seed": rng_seed}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--draws", type=int, required=True)
    p.add_argument("--rng-seed", type=int, required=True)
    p.add_argument("--confidence", type=float, required=True)
    p.add_argument("--within-folds", action="store_true")
    args = vars(p.parse_args())
    rows = json.loads(args.pop("file").read_text(encoding="utf-8"))
    print(json.dumps(compare(rows, **args), indent=2, allow_nan=False))

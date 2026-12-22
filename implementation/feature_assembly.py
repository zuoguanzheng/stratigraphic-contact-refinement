"""Feature assembly only. Model code and tensor imports omitted."""
from dataclasses import dataclass
import numpy as np
from ._contact_features import candidate_features
from ._contact_geometry import prediction_candidates, execution_rows, _physical_runs

@dataclass
class Group:
    origin: int
    pair: tuple
    support: np.ndarray
    actions: np.ndarray
    values: np.ndarray

    @property
    def rows(self):
        return self.support[self.actions]

    @property
    def keep(self):
        return int(np.searchsorted(self.rows, self.origin))

    def windows(self, md):
        return np.abs(md[self.rows, None] - md[self.support]) <= .5


def build(local, cls, edge):
    md, ref = local['depths'], local['refined']
    candidates = prediction_candidates(md, ref, max_shift_m=2.)
    allowed = execution_rows(md, ref, candidates)
    starts, stops = _physical_runs(md)
    real, virtual = [], []
    for c in candidates:
        origin = c['origin_row']
        rows = np.asarray(allowed[origin], dtype=np.int64)
        support = rows
        if len(rows) > 1:
            lo = max(int(starts[origin]) + 1, int(np.searchsorted(md, md[rows[0]] - .5)))
            hi = min(int(stops[origin]), int(np.searchsorted(md, md[rows[-1]] + .5, side='right')))
            support = np.arange(lo, hi, dtype=np.int64)
        real.append(dict(c, rows=rows))
        virtual.append(dict(c, rows=support))
    logits = cls.astype(np.float64)
    probs = np.exp(logits - logits.max(axis=0, keepdims=True))
    probs /= probs.sum(axis=0, keepdims=True)
    evidence = candidate_features(probs, edge, md, virtual)
    result = []
    pairs = np.eye(16, dtype=np.float32)
    for r, v, b in zip(real, virtual, evidence, strict=True):
        origin, a, z = (r[k] for k in ('origin_row','from_layer','to_layer'))
        support, actions = v['rows'], r['rows']
        legal = np.searchsorted(support, actions)
        values = b['values']
        origin_stats = np.broadcast_to(values[np.searchsorted(support, origin)], values.shape)
        direction = np.broadcast_to(np.r_[pairs[a], pairs[z]], (len(support), 32))
        limits = np.column_stack((md[support] - md[actions[0]], md[actions[-1]] - md[support]))
        matrix = np.column_stack((values, origin_stats, direction, limits)).astype(np.float32)
        result.append(Group(origin, (a, z), support, legal, matrix))
    return real, result

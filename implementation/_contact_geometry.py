"""Frozen prediction-only native candidate and execution geometry."""
import numpy as np

_EPS = 1.e-9
_MAX_GAP_M = .5

def _depths(md):
    md = np.asarray(md, dtype=np.float64)
    if md.ndim != 1 or not np.isfinite(md).all() or np.any(np.diff(md) <= 0):
        raise ValueError('finite strictly increasing native depths required')
    return md


def _labels(labels, n, *, truth=False):
    labels = np.asarray(labels)
    if (labels.shape != (n,) or not np.issubdtype(labels.dtype, np.integer)
            or np.any(((labels < 0) | (labels >= 16)) & ((labels != -100) if truth else True))):
        raise ValueError('integer native labels 0..15 required; truth alone permits -100')
    return labels


def _physical_runs(md, max_gap_m=_MAX_GAP_M):
    """Per-row inclusive starts and exclusive stops, without Python row loops."""
    n = len(md)
    starts = np.r_[0, np.flatnonzero(np.diff(md) > max_gap_m + _EPS) + 1]
    stops = np.r_[starts[1:], n]
    return (np.repeat(starts, stops - starts), np.repeat(stops, stops - starts))


def _candidate_arrays(candidates, n):
    result = []
    previous = -1
    for c in candidates:
        try:
            origin, a, b = c['origin_row'], c['from_layer'], c['to_layer']
            rows = np.asarray(c['rows'])
        except (KeyError, TypeError) as exc:
            raise ValueError('candidate origin/pair/native rows required') from exc
        if (any(not isinstance(v, (int, np.integer)) for v in (origin, a, b))
                or origin <= previous or not 0 <= a < 16 or not 0 <= b < 16 or a == b
                or rows.ndim != 1 or not len(rows) or not np.issubdtype(rows.dtype, np.integer)
                or rows[0] < 1 or rows[-1] >= n or np.any(np.diff(rows) <= 0)
                or origin not in rows):
            raise ValueError('ordered distinct candidate origins and native right endpoint rows required')
        result.append((int(origin), int(a), int(b), rows.astype(np.int64, copy=False)))
        previous = origin
    return result


def prediction_candidates(md, pred, max_shift_m=1., max_gap_m=.5):
    """Generate all existing physical-run transitions, without reading truth.

    Candidate right endpoint MDs lie within the physical shift radius and
    neighboring original event MD midpoints. A midpoint tie belongs to the
    later event, keeping the candidate sets disjoint and every segment alive.
    The first and last native row of each run retain their original classes.
    """
    md = _depths(md)
    pred = _labels(pred, len(md))
    if (not np.isfinite(max_shift_m) or max_shift_m < 0
            or not np.isfinite(max_gap_m) or max_gap_m <= 0):
        raise ValueError('finite nonnegative shift and positive gap required')
    if len(md) < 2:
        return []
    starts, stops = _physical_runs(md, max_gap_m)
    origins = np.flatnonzero((pred[1:] != pred[:-1])
                            & (np.diff(md) <= max_gap_m + _EPS)) + 1
    candidates = []
    for i, origin in enumerate(origins):
        lo = max(int(starts[origin]) + 1,
                 int(np.searchsorted(md, md[origin] - max_shift_m - _EPS)))
        hi = min(int(stops[origin]),
                 int(np.searchsorted(md, md[origin] + max_shift_m + _EPS, side='right')))
        if i and starts[origins[i - 1]] == starts[origin]:
            midpoint = (md[origins[i - 1]] + md[origin]) / 2
            lo = max(lo, int(np.searchsorted(md, midpoint)))
        if i + 1 < len(origins) and starts[origins[i + 1]] == starts[origin]:
            midpoint = (md[origin] + md[origins[i + 1]]) / 2
            hi = min(hi, int(np.searchsorted(md, midpoint)))
        candidates.append({'origin_row': int(origin),
                           'from_layer': int(pred[origin - 1]), 'to_layer': int(pred[origin]),
                           'rows': np.arange(lo, hi, dtype=np.int64)})
    return candidates

def execution_rows(md,refined,candidates):
    """Shared prediction-only policy independent of geometric resource success."""
    md=np.asarray(md);refined=np.asarray(refined)
    starts=np.r_[0,np.flatnonzero(np.diff(md)>.1875)+1];ends=np.r_[starts[1:],len(md)]
    actual={}
    for lo,hi in zip(starts,ends):
        anchors=(np.flatnonzero(refined[lo+1:hi]!=refined[lo:hi-1])+lo+1).tolist()
        for index,origin in enumerate(anchors):actual[origin]=(int(lo),int(hi),index==0 or index==len(anchors)-1)
    allowed={}
    for c in candidates:
        origin=int(c['origin_row']);pair=(int(c['from_layer']),int(c['to_layer']))
        if origin not in actual or actual[origin][2] or pair==(14,15):rows=(origin,)
        else:
            lo,hi,_=actual[origin];rows=tuple(int(r) for r in c['rows'] if lo<int(r)<hi)
        if origin not in rows: raise ValueError('shared execution policy lost KEEP')
        allowed[origin]=rows
    return allowed

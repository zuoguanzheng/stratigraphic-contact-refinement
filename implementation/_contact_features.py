"""Frozen 70-dimensional ASRF evidence; no curve or annotation inputs."""
import numpy as np
from ._contact_geometry import _depths, _candidate_arrays, _physical_runs

_EPS = 1.e-9
_MAX_GAP_M = .5

def _edge(edge_logits, n):
    edge = np.asarray(edge_logits, dtype=np.float64)
    if edge.shape != (1, n) or not np.isfinite(edge).all():
        raise ValueError('finite boundary logits with shape [1,T] required')
    return edge[0], np.exp(-np.logaddexp(0., -edge[0]))


def candidate_features(probabilities, edge_logits, depths, candidates,
                       scales=(.25, .5, 1., 2.)):
    """Return one unpadded [K,F] float32 matrix per refined event.

    Adjacent and window evidence is oriented to the event's from/to classes.
    Window means use actual native samples in the same physical run only.
    Log means clip probabilities at 1e-7. Entropy is divided by log(C).
    Empty windows return zero means/count/coverage; count exposes the missing
    support. Coverage is the fraction of the requested physical side interval
    inside the run's first-to-last native-depth support, zero if no sample is
    present. It is not a truth mask or a geological layer-thickness estimate.
    No absolute depth, annotations, or annotation-derived bounds are features.
    """
    md = _depths(depths)
    p = np.asarray(probabilities, dtype=np.float64)
    edge, edge_probability = _edge(edge_logits, len(md))
    scales = np.asarray(scales, dtype=np.float64)
    if (p.ndim != 2 or p.shape[1] != len(md) or not 2 <= p.shape[0] <= 256
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))
            or not np.allclose(p.sum(axis=0), 1., rtol=0, atol=1e-5)):
        raise ValueError('finite normalized class probabilities [C,T] required')
    if (scales.ndim != 1 or not len(scales) or not np.isfinite(scales).all()
            or np.any(scales <= 0) or len(np.unique(scales)) != len(scales)):
        raise ValueError('distinct positive physical scales required')
    arrays = _candidate_arrays(candidates, len(md))
    if not arrays:
        return []
    start, stop = _physical_runs(md, _MAX_GAP_M)
    logp = np.log(np.maximum(p, 1e-7))
    entropy = -(p * logp).sum(axis=0) / np.log(p.shape[0])
    prefix_p = np.pad(np.cumsum(p, axis=1), ((0, 0), (1, 0)))
    prefix_logp = np.pad(np.cumsum(logp, axis=1), ((0, 0), (1, 0)))
    names = ['edge_probability', 'edge_logit', 'offset_m', 'abs_offset_m',
             'adjacent_left_from_probability', 'adjacent_left_to_probability',
             'adjacent_right_from_probability', 'adjacent_right_to_probability',
             'adjacent_left_entropy', 'adjacent_right_entropy']
    suffixes = ['left_from_probability', 'left_to_probability',
                'right_from_probability', 'right_to_probability',
                'left_from_log_probability', 'left_to_log_probability',
                'right_from_log_probability', 'right_to_log_probability',
                'left_from_contrast', 'right_to_contrast', 'directed_contrast',
                'left_count', 'right_count', 'left_coverage', 'right_coverage']
    for scale in scales:
        names.extend(f'scale_{scale:g}m_{suffix}' for suffix in suffixes)
    result = []
    for origin, a, b, rows in arrays:
        if max(a, b) >= p.shape[0] or np.any(start[rows - 1] != start[rows]):
            raise ValueError('candidate pair and edges must have physical probability support')
        if np.any(start[rows] != start[origin]):
            raise ValueError('candidate positions must stay in the origin physical run')
        offset = md[rows] - md[origin]
        values = [edge_probability[rows], edge[rows], offset, np.abs(offset),
                  p[a, rows - 1], p[b, rows - 1], p[a, rows], p[b, rows],
                  entropy[rows - 1], entropy[rows]]
        center = (md[rows - 1] + md[rows]) / 2
        for scale in scales:
            left = np.maximum(np.searchsorted(md, center - scale - _EPS), start[rows])
            right = np.minimum(np.searchsorted(md, center + scale + _EPS, side='right'), stop[rows])
            nl = rows - left
            nr = right - rows

            def mean(prefix, layer, lo, hi, count):
                return (prefix[layer, hi] - prefix[layer, lo]) / np.maximum(count, 1)

            la = mean(prefix_p, a, left, rows, nl)
            lb = mean(prefix_p, b, left, rows, nl)
            ra = mean(prefix_p, a, rows, right, nr)
            rb = mean(prefix_p, b, rows, right, nr)
            lla = mean(prefix_logp, a, left, rows, nl)
            llb = mean(prefix_logp, b, left, rows, nl)
            rla = mean(prefix_logp, a, rows, right, nr)
            rlb = mean(prefix_logp, b, rows, right, nr)
            lc = np.where(nl > 0, np.clip((center - md[start[rows]]) / scale, 0., 1.), 0.)
            rc = np.where(nr > 0, np.clip((md[stop[rows] - 1] - center) / scale, 0., 1.), 0.)
            values.extend([la, lb, ra, rb, lla, llb, rla, rlb,
                           la - lb, rb - ra, (la - lb) + (rb - ra), nl, nr, lc, rc])
        matrix = np.stack(values, axis=1)
        matrix = np.clip(matrix, -np.finfo(np.float32).max, np.finfo(np.float32).max).astype(np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError('candidate evidence must remain finite')
        result.append({'rows': rows.copy(), 'values': matrix, 'feature_names': names.copy()})
    return result

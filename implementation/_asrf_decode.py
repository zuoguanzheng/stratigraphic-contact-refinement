"""Boundary-peak/majority decoding adapted from the pinned author postprocess.

Compatibility: uses builtin bool, stable logit->probability conversion, handles
single-row runs. Algorithm differences: physical gaps split runs; tie votes use
summed *probabilities* (author uses supplied raw scores) then smallest class ID.
This function receives no annotations or annotation-derived masks.
"""
from __future__ import annotations

import math

import numpy as np

MAX_GAP_M = 0.5


def decode(raw_cls_logits, boundary_logits, depths, threshold=.5, *, max_gap_m=MAX_GAP_M):
    """Decode one full-resolution well; strict interior local maxima as upstream."""
    cls = np.asarray(raw_cls_logits, dtype=np.float64)
    edge = np.asarray(boundary_logits, dtype=np.float64)
    md = np.asarray(depths, dtype=np.float64)
    if cls.ndim != 2 or not 2 <= cls.shape[0] <= 256 or edge.shape != (1, cls.shape[1]) or md.shape != (cls.shape[1],):
        raise ValueError("expected classification [C,T], boundary [1,T], depths [T]")
    if not (np.isfinite(cls).all() and np.isfinite(edge).all() and np.isfinite(md).all()) or np.any(np.diff(md) <= 0):
        raise ValueError("finite logits and strictly increasing depths required")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1 or not math.isfinite(max_gap_m) or max_gap_m <= 0:
        raise ValueError("valid probability threshold and positive physical gap required")
    if not len(md):
        return np.empty(0, dtype=np.uint8)
    exponential = np.exp(cls - cls.max(axis=0, keepdims=True))
    probabilities = exponential / exponential.sum(axis=0, keepdims=True)
    boundary = np.exp(-np.logaddexp(0., -edge[0]))
    boundary[boundary < threshold] = 0.
    prediction = cls.argmax(axis=0).astype(np.uint8)
    starts = np.r_[0, np.flatnonzero(np.diff(md) > max_gap_m + 1e-9)+1]
    stops = np.r_[starts[1:], len(md)]
    for begin, end in zip(starts, stops):
        run = boundary[begin:end]
        interior = np.flatnonzero((run[:-2] < run[1:-1]) & (run[2:] < run[1:-1])) + begin + 1
        cuts = np.r_[begin, interior, end]
        for left, right in zip(cuts[:-1], cuts[1:]):
            counts = np.bincount(prediction[left:right], minlength=cls.shape[0])
            modes = np.flatnonzero(counts == counts.max())
            # np.argmax returns the first maximum; modes are ascending IDs.
            winner = modes[np.argmax(probabilities[modes, left:right].sum(axis=1))]
            prediction[left:right] = winner
    return prediction

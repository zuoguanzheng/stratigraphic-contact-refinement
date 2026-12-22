"""Portable raw-log transformation for the frozen 40-channel ASRF input.

One well per call; no labels, learned normalization, references, or file reads.
See ``notes/features.md`` for the historical quality/grid input contract.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

RAW_CURVES = ("GR", "AC", "DEN", "RLLD", "RLLS", "SP", "CAL", "R25")
CURVES = RAW_CURVES
INVALID = (-9999., -999.25, 9999., 999.25)
QUALITY_GROUPS = ("complete_curves", "missing_DEN_CNL", "simplified_curve_set", "low_quality")
FEATURE_NAMES = tuple(
    [f"prob_{i}" for i in range(16)]
    + [name for curve in RAW_CURVES for name in (f"{curve}_local_robust_z", f"{curve}_present")]
    + ["layer_confidence", "prediction_entropy", "boundary_probability", "missing_curve_count",
       "quality_complete_curves", "quality_simplified_curve_set", "quality_low_quality", "absolute_md_scaled"]
)


def _depth_array(depths):
    depth = np.asarray(depths, dtype=float)
    if (depth.ndim != 1 or not len(depth) or not np.isfinite(depth).all()
            or np.any(np.diff(depth) <= 0)):
        raise ValueError("target DEPTH must be nonempty, finite and strictly increasing")
    return depth


def interpolate_raw_curve(raw, target_depths, curve, max_gap_m=.5):
    """Historical linear interpolation, without extrapolation or long-gap fill.

    Preserves upstream ``np.isclose(..., atol=1e-6)`` including its default
    relative tolerance; replacing that with rtol=0 would alter the method.
    """
    frame = raw if isinstance(raw, pd.DataFrame) else pd.DataFrame(raw)
    target = _depth_array(target_depths)
    if "DEPTH" not in frame or not np.isfinite(max_gap_m) or max_gap_m <= 0:
        raise ValueError("raw DEPTH or interpolation gap invalid")
    output = np.full(len(target), np.nan, dtype=np.float32)
    if curve not in frame or len(frame) == 0:
        return output
    work = frame[["DEPTH", curve]].copy()
    work["DEPTH"] = pd.to_numeric(work.DEPTH, errors="coerce")
    work[curve] = pd.to_numeric(work[curve], errors="coerce").replace(INVALID, np.nan)
    if np.isinf(work.to_numpy(float)).any():
        raise ValueError("raw DEPTH/curve contains infinity")
    work = work.dropna().sort_values("DEPTH").drop_duplicates("DEPTH")
    if not len(work):
        return output
    depths = work.DEPTH.to_numpy(float)
    values = work[curve].to_numpy(float)
    right = np.searchsorted(depths, target, side="left")
    exact = right < len(depths)
    exact[exact] &= np.isclose(depths[right[exact]], target[exact], atol=1e-6)
    output[exact] = values[right[exact]].astype(np.float32)
    left = right - 1
    selected = np.flatnonzero((~exact) & (left >= 0) & (right < len(depths)))
    if len(selected):
        gaps = depths[right[selected]] - depths[left[selected]]
        selected = selected[gaps <= max_gap_m + 1e-9]
        if len(selected):
            fraction = ((target[selected] - depths[left[selected]])
                        / (depths[right[selected]] - depths[left[selected]]))
            output[selected] = (values[left[selected]] + fraction *
                                (values[right[selected]] - values[left[selected]])).astype(np.float32)
    return output


def local_robust_z(depths, values, window_m=128., min_samples=4):
    """Centered inclusive physical-MD median/IQR scaling, exactly as upstream."""
    depth = _depth_array(depths)
    value = np.asarray(values, dtype=float)
    if (value.shape != depth.shape or np.isinf(value).any()
            or not np.isfinite(window_m) or window_m <= 0
            or type(min_samples) is not int or min_samples < 2):
        raise ValueError("local curve support geometry invalid")
    # Timedelta seconds are a computational proxy for metres, not timestamps.
    series = pd.Series(value, index=pd.to_timedelta(np.round(depth, 6), unit="s"))
    rolling = series.rolling(pd.Timedelta(seconds=float(window_m)), center=True,
                             closed="both", min_periods=min_samples)
    median = rolling.quantile(.5).to_numpy()
    scale = rolling.quantile(.75).to_numpy() - rolling.quantile(.25).to_numpy()
    present = np.isfinite(value)
    supported = present & np.isfinite(median) & np.isfinite(scale) & (scale > 1e-9)
    z = np.zeros(len(depth), dtype=np.float32)
    z[supported] = np.clip((value[supported] - median[supported]) / scale[supported], -5., 5.)
    return z, present.astype(np.float32)


def quality_group_from_missing_rates(curve_missing_rates: Mapping[str, float]) -> str:
    """Historical report-category precedence, including the DEN/CNL category.

    Rates must describe the original quality-report channels; they are not
    recomputed from locally interpolated ASRF channels.
    """
    rates = dict(curve_missing_rates)
    if (not rates or any(not isinstance(c, str) or isinstance(v, (bool, np.bool_))
                         or not isinstance(v, (int, float, np.integer, np.floating))
                         or not np.isfinite(v) or not 0 <= v <= 1 for c, v in rates.items())):
        raise ValueError("source quality missing rates must be finite fractions")
    category = "complete_curves"
    den_cnl = [v for c, v in rates.items() if c in {"DEN", "CNL"}]
    if den_cnl and np.mean(den_cnl) >= .7:
        category = "missing_DEN_CNL"
    if len(rates) <= 4:
        category = "simplified_curve_set"
    if np.mean(list(rates.values())) >= .5:
        category = "low_quality"
    return category


def build_asrf_features(raw, target_depths=None, *, quality_group: str,
                        historical_float16: bool = True) -> np.ndarray:
    """Return float32 ``[N,40]`` in ``FEATURE_NAMES`` order for one well.

    ``raw`` is a DataFrame or column mapping containing DEPTH in metres and
    zero or more named RAW_CURVES. ``target_depths`` preserves the caller's
    grid; when omitted raw DEPTH must already be strictly increasing.
    ``quality_group`` is required because the archived category was supplied
    by a separate quality report. Unknown categories are rejected.

    The default reproduces historical float16 feature storage followed by
    float32 loading. Set historical_float16=False only for diagnostic use.
    """
    frame = raw if isinstance(raw, pd.DataFrame) else pd.DataFrame(raw)
    if "DEPTH" not in frame:
        raise ValueError("raw input requires DEPTH in metres")
    if "WELL" in frame and frame.WELL.nunique(dropna=False) != 1:
        raise ValueError("build_asrf_features accepts one well at a time")
    if quality_group not in QUALITY_GROUPS:
        raise ValueError(f"quality_group must be one of {QUALITY_GROUPS}")
    if type(historical_float16) is not bool:
        raise ValueError("historical_float16 must be boolean")
    depth = _depth_array(frame.DEPTH if target_depths is None else target_depths)
    matrix = np.zeros((len(depth), len(FEATURE_NAMES)), dtype=np.float32)
    matrix[:, :16] = 1. / 16.
    missing = np.zeros(len(depth), dtype=float)
    for j, curve in enumerate(RAW_CURVES):
        values = interpolate_raw_curve(frame, depth, curve).astype(float)
        values[np.isin(values, INVALID)] = np.nan
        if curve in {"RLLD", "RLLS", "R25"}:
            values = np.log10(np.where(values > 0, values, np.nan))
        z, present = local_robust_z(depth, values)
        matrix[:, 16 + 2*j] = z
        matrix[:, 17 + 2*j] = present
        missing += present == 0
    matrix[:, 35] = missing / 8.
    for j, category in enumerate(("complete_curves", "simplified_curve_set", "low_quality")):
        matrix[:, 36 + j] = float(quality_group == category)
    matrix[:, 39] = np.clip((depth - 1000.) / 500., -2., 2.).astype(np.float32)
    if historical_float16:
        matrix = matrix.astype(np.float16).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("ASRF feature matrix nonfinite")
    return matrix

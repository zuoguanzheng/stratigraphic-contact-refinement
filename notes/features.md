# Raw curves and the 40 input channels

The [feature transform](../implementation/features.py) accepts an in-memory mapping or DataFrame with one increasing measured-depth axis (`DEPTH` in metres) and named curves. The forward example supplies every channel on a complete 0.125 m grid and sets `quality_group="complete_curves"`. It does not derive the historical quality report from these curves. No command accepts an input filename.

| Columns, starting at zero | Meaning |
|---|---|
| 0–15 | Constant 1/16 placeholders |
| 16–31 | Alternating local robust values and presence flags for GR, AC, DEN, RLLD, RLLS, SP, CAL and R25 |
| 32–34 | Three zero-valued legacy fields |
| 35 | Fraction of the eight curves missing |
| 36–38 | Indicators for complete, simplified and low-quality sets. The missing-density/neutron category leaves all three at zero. |
| 39 | Measured depth minus 1000 m, divided by 500 m and clipped to [−2, 2] |

Curve interpolation drops missing entries, sorts by depth and removes duplicate depths. It uses a maximum 0.5 m bracket and no extrapolation. The exact-sample comparison retains NumPy's default relative tolerance in addition to an absolute tolerance of 0.000001 m. RLLD, RLLS and R25 use base-10 logarithms of positive values.

Centred 128 m windows use the available values of the current sequence. Subtract the rolling median and divide by the rolling interquartile range. Clip to [−5, 5]. Missing values, fewer than four observations or a range at most 1e−9 give a zero numeric feature. Presence is tracked separately. The default converts to float16 and back to float32. Centred processing uses future depths.

The learned feature scaling of the downstream contact heads is a different operation. This example uses the identity transform and clipping at ±10 on the [174 contact features](../FEATURES.md). No field scaling constants are included.

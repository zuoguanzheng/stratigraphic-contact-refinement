# Follow one edit

## 1. Separate possible reference depths from permissible actions

Run `python -I -B -S run.py demo`. In [example.json](example.json), each row represents 0.125 m and an offset of zero denotes the original pick. Possible reference positions span −1.5 to +1.5 m. Centres span −1 to +1 m. The original cannot win a forced move, yet its mass of 0.02 remains available. The no-match mass of 0.11 supplies no credit. No mass is renormalized.

Find the largest single non-original mass. It is 0.240 at −0.875 m. Now sum every mass within 0.50 m of +0.500 m, including the two endpoints. This gives 0.585. The exact scan and the moving sum in [mechanism.py](mechanism.py) agree at every centre. This uniform-grid example uses absolute displacement to break ties. The four-arm implementation uses displacement in native rows, including on irregular grids.

With neighbours fixed at −2.5 and +2.5 m, the artificial target lengths are 1.875 and 2.625 m. A pick at +0.500 m yields 3.000 and 2.000 m. Absolute errors sum to 1.750 m. The smaller contact error need not improve the two lengths.

## 2. Inspect the four-arm trace

Run `python -I -B -S run.py trace`. Open the first member of `well_seeds` with `selected` equal to one. The site was selected by a deterministic ordering before any method was scored. The four `actions` share an original row. Scores are exact rational strings. See [synthetic_rehearsal.py](synthetic_rehearsal.py) for candidate partitions, the 2 m radius, run boundaries, support expansion, locked cuts and one-third allocation.

| Rule | Score to maximize at each legal non-original row |
|---|---|
| MAP | Position probability at that row |
| WIN | Position probability within the inclusive half-metre window |
| BOX | Window sum of boundary responses divided by all boundary responses on the support |
| HIT | Direct half-metre hit response at that row |

Exact ties prefer the smallest row shift and then the shallower row. The expected missing-response example deliberately returns a failed arm with no replacement site. Empty strata can receive a zero quota. The built-in test checks the entire trace against [example_result.json](example_result.json).

## 3. Trace the numerical path

Run `python -I -B run.py implementation` in the optional environment. This is a separate regular-grid fixture. It begins with 41 samples on a 0.125 m grid. The initial changes occur at rows 4, 16 and 30. The outer changes stay fixed. Midpoint partitioning leaves rows 10 through 22 for the middle cut. The scoring support extends over rows 6 through 26.

| Rule | Middle row | Hits at 0.25 / 0.50 m | Complete intervals at 0.25 / 0.50 m |
|---|---:|---:|---:|
| Initial path | 16 | 2 / 3 | 0 / 2 |
| MAP | 10 | 2 / 2 | 0 / 0 |
| WIN | 18 | 3 / 3 | 2 / 2 |
| BOX | 14 | 2 / 2 | 0 / 0 |
| HIT | 21 | 3 / 3 | 2 / 2 |
| Guarded WIN and guarded BOX | 16 | 2 / 3 | 0 / 2 |

The artificial reference changes at rows 4, 19 and 30. The guard sees only the original and proposed paths and their common depth grid. It conservatively returns both window proposals to row 16. In this example that choice removes a real improvement on the invented WIN path. Scoring uses one-to-one matches within each observable run and directed pair. Separate checks cover gaps, unknown labels, repeated contacts and the strict length cutoff below 2 m.

All examples illustrate calculations. They use different artificial fixtures and cannot be pooled. The code in [numerical_check.py](numerical_check.py) contains the entire regular-grid construction.

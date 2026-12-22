# Frozen scores at different decision and scoring tolerances

Run `python -I -B -S run.py tolerance` from this directory. This standard-library example prints 18 records: WIN and BOX, each with decision-window radii 0.25, 0.50 and 1.00 m crossed with scoring tolerances 0.25, 0.50 and 1.00 m. Fractions in JSON are exact strings in metres or probability units. The original examples and four-rule half-metre comparison remain available.

Every offset, probability, boundary response and reference is written by hand in [cross_tolerance.py](cross_tolerance.py). No model is fitted, loaded or queried. This illustrates changing a decision radius after training: the same finite support, posterior, no-match mass, normalized boundary scores, original contact and legal alternatives are reused at every radius. The example itself involves no training and no real wells. Its single synthetic reference is used only after selecting a depth, for an inclusive hit check. With one reference and one prediction, the hit is also that artificial pair's matched F1; no population effect or uncertainty interval is estimated.

Support is −1.00 to +1.00 m at quarter-metre increments. Legal depths are −0.50, −0.25, 0, +0.25 and +0.50 m. Zero is the original contact and is excluded from the compulsory replacement menu, while still contributing score mass. WIN sums the unconditional posterior inside an inclusive window and gives no credit to the 0.10 no-match mass. It does not condition on a local match. BOX divides all boundary responses by their sum on the same support once, then sums those normalized responses within the window. It does not normalize separately in each window.

| Decision radius (m) | WIN offset (m) | BOX offset (m) | WIN score at chosen offset | BOX score at chosen offset |
|---|---|---|---|---|
| 0.25 | +0.50 | +0.50 | 0.40 | 0.61 |
| 0.50 | +0.25 | +0.50 | 0.64 | 0.74 |
| 1.00 | +0.25 | +0.25 | 0.87 | 0.98 |

The invented reference is −0.25 m. An offset of +0.50 m has error 0.75 m and hits only at 1.00 m. An offset of +0.25 m has error 0.50 m and hits at 0.50 and 1.00 m. The scoring tolerance never changes the chosen offset. Ties prefer smaller movement, then the shallower depth. This regular grid makes movement measured in rows and metres rank identically.

The 1.00 m radius is explicitly **truncated by frozen finite support**: the winning nominal window is [−0.75, +1.25] m, but only existing rows through +1.00 m contribute. No probability is extrapolated, support expanded, missing mass recovered or head retrained. More generally, the manuscript's historical support was constructed with a 0.50 m extension beyond legal limits; increasing the decision radius to 1.00 m cannot supply unavailable outer rows. Such a check measures a finite-support decision change after training, not performance of a head trained with a wider support.

[Tests](test_cross_tolerance.py) check independently calculated winners and masses, endpoint inclusion, scale-invariant BOX normalization, exclusion of no-match credit, 1 m truncation, deterministic ties, fixed choices across scoring tolerances, and invalid fixtures. These checks illustrate the operations in manuscript Sections 4.5 and 5.3, Table 3 and Section S21. They cannot reproduce that empirical table, field predictions, the multistage workflow (Table 5), or P11 (Section S22). No restricted observations, trained parameters or historical empirical counts are included.

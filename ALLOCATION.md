# From scored contacts to ordered intervals

A well can have several plausible picks for one contact. Several wells may also compete for the same allowance. This module separates estimation, allocation and evaluation so that an interpreter can examine each decision. It accepts user-supplied candidate scores. It contains no field examples, well identifiers, learned coefficients or training records.

## Run a complete allocation example

Use Python 3.10 or later and the NumPy and SciPy versions in [requirements.txt](requirements.txt). No accelerator, internet access or neural network is needed once these packages are installed. Run from the repository root.

~~~sh
python -B allocation.py allocation_example.json
python -B -m unittest -v test_allocation
~~~

The first pass must take exactly two changes, one on each artificial path. Two equally useful alternatives for the first contact of A differ in harm. Minimising harm at the optimum selects a2 and b1. The second pass retains a lock, rejects a negative score and takes only a5. The two final lists of cuts are [7, 13, 18] and [4, 12, 16]. The printed audit reports the selected identifiers and the sum of the unrounded utilities for each pass. There is no reference interpretation in this input.

## Input and decision rule

Each path key identifies one well and one initialisation. Supply one continuous section per path. A cut is the zero-based index of the first sample of the lower unit. The ordinals in the cut list keep the same unit identities throughout. Each new pass receives the previous output. Generate depths on the updated grid before sending a second set of proposals.

- `paths` maps path keys to a sample count (`rows`) and a strictly increasing list of internal `cuts`. Omit immovable contacts from the candidates, or use `locked` pairs of [path, contact index].
- `passes` is an ordered list. In each pass, supply a list of `candidates` with a unique `id`, a `path`, a zero-based contact `index`, the current row `from`, an admissible destination `to` and finite `utility`. An old origin, an out-of-bounds destination or incompatible quotas stop the calculation. The caller screens section limits, unit identity, score thresholds and depth eligibility. No manual label belongs in a proposal.
- `exact` sets an equality. If there is no feasible selection, stop. `cap` sets an upper bound and removes nonpositive scores. Use only one. A cap permits an empty result. For a new basin, choose the rule and quotas before seeing the manual interpretations. Development counts are not a scaling rule for another batch.
- Each group has `ids` and one or both of `min` and `max`. Set both limits to the same count to match a stratum. Optional `weights` give per-action costs for a linear bound. Include all candidates outside a baseline as a group to limit replacements. For incompatible spans, pass a list of two-element `forbidden_pairs`. Overlapping groups are allowed.
- `precision` specifies decimal places for rounding the primary objective to integers. Set `minimise_harm` to true with this precision and a `harm` on every candidate to minimise total harm at the same integer optimum. In a tie between multiple optimal sets the solver may return any optimum. Save the chosen identifiers and library versions to replay the exact path.

For each option j the binary variable x[j] selects a shift. Maximise the sum of utility[j] times x[j], with at most one selection per contact. The revised row at each contact equals its initial row plus the sum of its selected displacements. Consecutive revised rows must differ by at least one. The solver requests zero relative gap and checks the returned rows and constraint bounds. The actual measured depths enter candidate generation and evaluation. Row indices are used only for order and identity.

## First pass on one contact

Call `initial_choices(md, support, legal, origin, views, primary)` in [allocation.py](allocation.py). Supply increasing measured depths in metres, sorted support row indices, sorted eligible row indices including the initial position, and the initial row. The three keys of `views` are the strings 31, 32 and 33. Each entry has `posterior` and `box` vectors aligned to the same support plus a scalar `null`. The primary seed is a string. The return value separates mandatory alternatives from decisions conditional on an improvement in window mass. Use the same legal centres for both window variants. Probability on an outer row can affect the full sum without making that row an eligible centre. See [the unit tests](test_allocation.py) for exact inputs and expected values. The unweighted single-head four-rule example is in [decision.py](implementation/decision.py).

## How the published workflow uses these operations

[workflow_settings.json](workflow_settings.json) records the development settings, including alternative branches, in execution order. It is a specification, not a candidate file. Read the following together with Algorithm 2. A path means one well and seed. The numbers below identify decision checkpoints, not independent samples.

| Checkpoints | Evidence and decisions |
|---|---|
| 1 | Fix the primary geometry. Give the two secondary seed views half of the weight remaining after the primary view. A new WIN window must have strictly more mass than the current one. Select sites once and keep them common to MAP, WIN and BOX. Each branch rebuilds independently. The score-independent four-rule comparison instead uses [site_ranking.py](implementation/site_ranking.py) and stops after one reconstruction. |
| 2–3 | Test two alternative basal updates from 1. Keep candidates near raw or decoded basal anchors that meet the fitted gain and harm criteria. Prefer higher net gain, then fewer rows, then shallower depths. The conditional branch falls back to the multiview branch when needed. Do not add the two paths. |
| 4–6 | Exclude the query well and its receiving fold from the training references. Require unique corresponding transitions in both other seeds. Rank by score then depth. Skip repeated pairs and overlapping spans. Check waveform cost from the same starting path as 4. Keep the earlier depth if support or improvement is insufficient. Accept compatible common additions only when the median increase in adoption probability exceeds the threshold. |
| 7–9 | Consider equal, opposite shifts of a unit’s ends, then proposals from a locked neighbour. For peer support, require unique reciprocal nearest contacts of the same type in the same section. Both peers must lie on the same side of the origin and the candidate must approach both. Add the change in normalised gamma-ray rank when available. |
| 10–11 | Set common quotas to the smallest eligible count within seed and signed displacement. Rank the selected arm by network utility. Within two utility tiers, withdraw the bottom quarter by a weighted rank of utility, mean contrast change and contrast change projected onto log lag. Retain moves without usable gamma-ray windows. |
| 12–13 | Both supporting picks must move from outside the original tolerance window to inside the new window. Check the median worst-phase loss. For remaining eligible depths compare measurements withheld between the two flanks with their predictions. Rank by the second-largest improvement in log likelihood per reassigned sample. |
| 14–16 | Use one shared allowance. Two model groups must propose the same beneficial step. A veto can only cancel it. Later additions need five distinct training references. Test an unlocked basal contact using identity and window mass. Prefer the shortest eligible shift, then greater mass, then shallower depth. |
| 17–19 | Start a separate block. Solve for the first exact count. For the next allocation enforce group totals, membership and risk bounds relative to the supplied anchors. Minimise corrected harm at the optimal integer utility. Rebuild candidates before adding the third group. |
| 20–21 | Rank origins by the mean recovery score across two training halves and retain their eligible alternatives. Stop if the fixed count cannot be met. Replace within the incoming group under the per-fold limit, first using agreement of the leading options and then joint states of the old and new picks. Only this group is eligible for withdrawal. Return to the earlier depth only for strictly positive predicted benefit. |
| 22 | Use the weighted combination of the existing local/window estimate and the rescaled quantile estimate. Substitute local estimates when support is insufficient. Drop nonfinite scores and excessive shifts. Enforce the seed-by-fold counts in the settings. |
| 23–25 | Refresh proposals each time. Use `shift_utility`, first on ordinary then on calibrated probabilities. In `final_utility` multiply exclusive new and old mass by the smaller observation probability. Add old mass times the positive drop in observability to the loss. Average gain minus twice loss with the previous utility. Each cap applies afresh. |
| Optional guard | Run [protect_thin_intervals](implementation/thin.py) after the final pass. For each eligible adjacent pair consider all feasible reference endpoints near the original picks. Intersect admissible limits for both tolerances. Restore offending cuts and any neighbours that would otherwise collide. The same guarded path is scored at both tolerances. |

## Reuse with other data

Call `solve(paths, specification)` once per stage when scores depend on earlier choices. The returned path and audit become inputs to your own candidate generator. The CLI can also read a sequence of previously prepared compatible proposals. It rejects inconsistent origins. To rebuild labelled intervals, retain the initial ordered label sequence and call `implementation.decision.rebuild` with the original path and a mapping from original cut rows to final cut rows. Protect on that same original grid. Freeze both the protected and unprotected paths before accessing reference labels. The [whole-well example](WHOLE_WELL.md) illustrates feature assembly, scoring, reconstruction and the final guard.

The allocator solves the supplied constraints. It does not generate historical offers, train auxiliary predictors, infer locks from field data or make empirical allocations from the settings alone. Exact field reconstruction also needs restricted grids, quality flags, fitted predictors, candidate lists, chosen solutions and manual interpretations. No command here reproduces field tables from synthetic data.

## Paired statistics on frozen counts

[paired_counts.py](paired_counts.py) accepts a JSON list. Each row contains a well ID, seed, fold, method (all strings), and integer counts of matches, assessable predictions and references. Supply two methods at one tolerance. Include every seed for every well. Method-specific prediction counts may differ. A minimal input for checking the arithmetic is

~~~json
[
  ["A","s1","f","left",3,4,4], ["A","s1","f","right",2,4,4],
  ["B","s1","f","left",2,4,4], ["B","s1","f","right",2,4,4]
]
~~~

Save this JSON outside the checkout as counts.json in the parent directory. Then run

~~~sh
python -B paired_counts.py ../counts.json left right --draws 100 --rng-seed 7 --confidence 0.95
~~~

The expected difference is 12.5 percentage points. One well gains a match and one ties. The program pools by seed, averages the resulting F1 scores and resamples physical wells, retaining both methods and every seed together. Use `--within-folds` to hold stratum sizes fixed. Set the confidence level to 1 minus the family error rate divided by the number of planned comparisons for Bonferroni intervals. Replicating an exact historical interval also requires the original inputs, sampling order and random stream. These intervals condition on the frozen predictions and allocation. They do not incorporate model selection or spatial dependence.

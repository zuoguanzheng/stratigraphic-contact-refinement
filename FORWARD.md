# From artificial curves to matched contacts

Run `python -I -B run.py forward` after installing [the optional dependencies](requirements-forward.txt). All indices are zero based. Inspect [the example](forward_example.py) for every coefficient and input. No random draw is used as a final parameter. The code overwrites the entire parameter set, disables gradients and dropout, and restores the CPU random state after model construction.

## 1. Encode a short artificial log

Each of three sequences has 48 samples spaced by 0.125 m. The first four curves have positive plateaus in different blocks of 12 rows. The SP curve has pulses at 12, 24 and 36. A prescribed quality category and the [40-channel transform](notes/features.md) yield a finite 48 × 40 matrix. These are designed signals, not realistic measurements. The three fixtures deliberately share their contact pattern.

The [ASRF network](implementation/_asrf_model.py) has 64 hidden channels, ten dilated layers per stage, four stages per branch and 16 output classes. The constructed weights route selected channels through the network. Zero residual branches leave the routed signal unchanged. The class path has four blocks, and boundary decoding locates cuts at 12, 24 and 36. A working forward pass verifies wiring, shapes and interfaces. It cannot assess a learned representation or replace training.

## 2. Build legal actions and location probabilities

The outer contacts have no permitted alternative. The middle contact has origin 24, legal rows 18–29 and support rows 14–33. Midpoint ties go to the later contact. A position may contribute probability even when it cannot be chosen. Both compulsory rules exclude 24 as a centre.

The [feature map](FEATURES.md) gives 20 × 174 values for the middle group. The other two groups each have one row. For the two [heads](implementation/contact_head.py), invented zero centres and unit spreads reduce standardisation to clipping at ±10. The two hand-set heads use opposite signs for the offset input. The position head has a single softmax over every valid row plus a no-match state. The direct head applies separate sigmoid transforms to row logits. Padded rows carry zero mass. A check compares every response, including the no-match probability, between a padded batch and separate forward calls with absolute tolerance 0.000002.

## 3. Rank without seeing outcomes

[Site selection](site_example.py) strips the inputs down to a known artificial catalogue. Within a seed, fold and directed class pair, the historical rule ranks eligible sites by the raw SHA-256 digest of the UTF-8 bytes of `well|seed|origin|common-readout-v1`, then by catalogue index. No newline is appended. For SYNTH-A the actual string is `SYNTH-A|31|24|common-readout-v1`. The ranks are C, A, B. A quota of two gives input indices 1 and 7 in catalogue order.

The example uses one fictitious fold, a seed identifier, three invented names and a supplied quota. The original plan and inherited per-group budgets are absent. The older `trace` and `implementation` fixtures allocate about one third in each stratum under a different key. The neural example uses the numerical key only to address the already selected sites.

## 4. Inspect the placements

At each selected origin, read `score_rows` and the four aligned vectors in `scores`. The winning rows have the largest values. Exact ties favour the shortest movement in rows and then the shallower row. The implementation does not apply a historical convention that could retain a recorded proposal within a small numerical tolerance of the maximum.

| Rule | Middle row | Depth change from row 24 | Basis |
|---|---:|---:|---|
| MAP | 29 | +0.625 m | Eligible point mass |
| WIN | 28 | +0.500 m | Probability in a closed ±0.50 m window |
| BOX | 23 | −0.125 m | Boundary response in the window divided by the total over the support |
| HIT | 18 | −0.750 m | Direct sigmoid response at a legal row |

For WIN at row 28, sum posterior entries at native rows 24–32. Rows 30–32 extend past the legal menu. The mass at the original row 24 contributes even though the selected site must move. The no-match outcome earns zero credit. Nothing is renormalised after either exclusion. For the unselected sequence, all paths retain row 24 and the score lists are empty.

## 5. Match only after reconstruction

The guard sees the two proposed window paths and the initial path, with no reference input. It restores row 24 in both proposals. Once all paths have been made read-only, the example creates an artificial reference with cuts at 12, 27 and 36. The whole-well assignment prioritises hit count, then absolute measured-depth residual. An ordered dynamic program checks maximum cardinality.

For either selected sequence, the hit counts at 0.25 and 0.50 m are 3 and 3 for MAP and WIN, 2 and 3 for BOX and the initial path, and 2 and 2 for HIT. These checks exercise inclusive tolerance endpoints. The returned `matching` object also lists matched identities, complete thin intervals and the 1 m sensitivity assessment. Agreement here is specific to this artificial reference.

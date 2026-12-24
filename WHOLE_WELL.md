# Follow one well from curves to intervals

A good estimate of interval length can conceal two misplaced contacts. Open the report at **PASS_2** and examine **U5**. Both contacts are 1.750 m too deep, yet the length is exact. Switch to **PASS_2_GUARD** to see which positions return to the initial subdivision and which errors remain.

This exercise uses one deliberately constructed well. Its markers, coefficients, quotas and reference picks are artificial. It teaches how to inspect a subdivision. It cannot rank trained methods or reproduce the article's field scores.

## Run the example

Use Python 3.10 or later and [the forward dependencies](README.md#optional-numerical-and-neural-examples). Install them outside the checkout. From the repository root with that environment active, run the following in a POSIX shell or Windows Command Prompt.

~~~sh
python -I -B run.py well-check
python -I -B run.py whole-well > ../well.json
python -I -B run.py well-report > ../well.html
python -I -B -S check_whole_well.py < ../well.json
~~~

In Windows PowerShell, use the interpreter created in the [installation example](README.md#optional-numerical-and-neural-examples). Explicit UTF-8 output also works in PowerShell 5.1.

~~~powershell
$python = "..\contact-env\Scripts\python.exe"
& $python -I -B run.py well-check
& $python -I -B run.py whole-well | Set-Content -Encoding UTF8 ..\well.json
& $python -I -B run.py well-report | Set-Content -Encoding UTF8 ..\well.html
Get-Content -Raw -Encoding UTF8 ..\well.json | & $python -I -B -S check_whole_well.py
~~~

Open `well.html` locally in a browser with JavaScript enabled. The page embeds its data and works offline. Choose a curve, a subdivision and one of the two thin units. Read the corresponding contact and interval tables below the profile. The language control switches between English and Chinese. The template `well_view.html` requires the output of `well-report`.

## How to read the profile

**1. Start with the decoded path.** The grid contains 172 measured depths (MD) from 500.000 to 521.375 m at 0.125 m spacing. The eight artificial channels are GR, AC, DEN, RLLD, RLLS, SP, CAL and R25. The channels carry deliberately placed markers. The [feature builder](implementation/features.py) produces 40 channels. The ASRF network uses hand-set coefficients. Its decoder yields units U0 through U7, separated at rows 16, 44, 56, 84, 114, 124 and 156. Each zero-based cut row is the first sample of the deeper unit.

**2. Compare four picks on common ground.** The first and last contacts stay fixed in this fixture. The four rules must each move the five interior contacts to admissible non-origin rows. A neighbouring midpoint belongs to the deeper contact. The legal centres keep the units in order. The support used to score a centre can extend beyond these centres. The [174 features](FEATURES.md) supply the local prediction heads.

| Rule | Quantity maximised at an eligible centre |
|---|---|
| MAP | Position probability at that row |
| WIN | Sum of position probabilities within ±0.50 m, with no-match mass excluded and no renormalisation |
| BOX | Sum of boundary scores within ±0.50 m divided by the sum over the full local support |
| HIT | Direct response for a hit at that centre |

Ties favour the smaller displacement and then the shallower row. Use `audit.fixed_contacts` to inspect the support, allowed rows, scores and decisions. Only MAP and WIN share the same location distribution.

**3. Start again from ASRF for the two-pass exercise.** Compare each best non-origin WIN window with the window at the current pick. Rank offers by the difference in mass, largest first, breaking ties by increasing contact index. Accept only strictly positive differences. Allow at most two edits in the first pass and one in the second. A moved contact cannot move again. These choices are teaching rules. A positive difference is a local model score and can accompany an actual loss of agreement.

The first pass accepts 124 → 139 and 56 → 69. At U4/U5, row 118 was the deepest legal candidate from row 114 and was proposed but skipped. The new U5/U6 pick at 139 changes the adjacent midpoint. Pass two retains the ASRF outputs and rebuilds the menus, local features and head responses from the updated subdivision. Row 126 is now allowed and wins at U4/U5. Inspect `audit.selective_rounds` to compare the offers.

**4. Apply the terminal guard.** The [guard](implementation/thin.py) uses the initial and proposed subdivisions, measured depths and order constraints. It may restore original rows without seeing the reference picks. It is applied separately to WIN, BOX and PASS_2. Restoration indices are recorded in `audit.restored_contact_indices`. Protection can also undo useful edits. It makes no general promise of higher F1.

**5. Evaluate after all ten paths are fixed.** [Prediction](whole_well.py) takes no reference argument. The evaluation function receives immutable depth and path arrays and a separately specified reference. The seven reference cuts are 16, 51, 58, 91, 112, 125 and 156. Each directed unit pair occurs once. A hit requires the same directed pair and an absolute MD error of at most 0.50 m. F1 is twice the number of hits divided by the sum of reference and predicted counts. Both counts are seven here.

For U1 through U6, subtract the top MD from the base MD on each path. Average the six absolute differences from the reference lengths, regardless of contact hits. The two end units each lack one bounding contact. Length is measured along the well. Reference intervals shorter than 2 m are thin. U2 measures 0.875 m and U5 measures 1.625 m. A complete interval has both bounding contacts matched. Only U5 begins complete.

## Expected results

| Path | Hits out of 7 | F1 | Interval MAE (m) | Complete thin units |
|---|---:|---:|---:|---|
| ASRF | 5 | 0.714286 | 0.625000 | U5 |
| MAP | 3 | 0.428571 | 0.875000 | None |
| WIN | 3 | 0.428571 | 0.916667 | None |
| BOX | 5 | 0.714286 | 0.666667 | U5 |
| HIT | 2 | 0.285714 | 1.416667 | None |
| PASS_1 | 3 | 0.428571 | 1.625000 | None |
| PASS_2 | 2 | 0.285714 | 1.625000 | None |
| WIN_GUARD | 5 | 0.714286 | 0.625000 | U5 |
| BOX_GUARD | 5 | 0.714286 | 0.666667 | U5 |
| PASS_2_GUARD | 5 | 0.714286 | 0.625000 | U5 |

For U5, the reference rows 112 and 125 correspond to 514.000 and 515.625 m. PASS_2 gives 515.750 and 517.375 m. Both lengths equal 1.625 m, but the intervals occupy different parts of the well. The guard returns the contacts to 514.250 and 515.500 m. Both now match, although the length error rises from zero to 0.375 m. U2 remains incomplete. No path exceeds ASRF in contact F1 here.

## What gets checked

[Eleven tests](well_checks.py) exercise input flow, deterministic predictions, separation of reference information, admissibility, scoring, pass budgets, interval accounting and restoration. The [fixed expectations](whole_well_expected.json) make changes to the example visible. The [independent check](check_whole_well.py) imports only the standard library. From the emitted JSON it recalculates the four scores, choices, two passes, per-contact hits, F1, length errors and thin-unit accounting. It also checks restoration against possible initially matched thin intervals on this grid. It does not rerun neural inference. Its unique-pair shortcut applies only to this fixture.

The [method map](METHOD_MAP.md) separates these tests from historical fitting, site selection, full-workflow comparisons and field validation.

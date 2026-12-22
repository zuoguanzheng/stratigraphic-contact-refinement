# Stratigraphic contact refinement

**Version 0.3.0** · [MIT licence](LICENSE) · [Tutorial](TUTORIAL.md) · [Inputs and outputs](USER_GUIDE.md) · [Methods and code](METHOD_MAP.md)

Companion software for *Tolerance-aware placement of ordered stratigraphic contacts from well logs*.

Which depth should separate two adjacent units when several positions are plausible? The examples distinguish the depths at which a reference contact may lie from the depths at which the predicted sequence permits a pick. A reference depth outside a movement limit can still contribute to the score of a nearby legal centre.

The program compares the posterior mode (MAP), posterior window mass (WIN), a window over boundary scores (BOX) and a direct hit score (HIT). It rebuilds the ordered sequence and matches contacts one-to-one. The [cross-tolerance example](CROSS_TOLERANCE.md) changes the decision radius independently of the scoring tolerance, using one fixed distribution.

All included inputs are synthetic. The examples check the decision and matching logic on a CPU. No field data, trained parameters, training pipeline or empirical evaluation results are distributed.

## Try it in under a minute

From the repository root, run the following commands with Python 3.10 or later. No third-party packages are required for these checks.

~~~sh
python -I -B -S run.py demo
python -I -B -S run.py tolerance
python -I -B -S run.py test
~~~

In the worked example, the point mode is 0.875 m shallower than the origin and the window pick is 0.500 m deeper. The second pick meets the half-metre criterion even though the summed error in the adjoining lengths increases. The tests check these results and the edge cases described below.

## Standard-library commands

~~~sh
python -I -B -S run.py verify
python -I -B -S run.py sites
python -I -B -S run.py trace
~~~

The scripts read only supplied files and write results to the terminal. Keep saved output, caches and environments outside the checkout. All commands check the exact inventory and digests first. A new file or a changed file stops the command. The check ignores the top-level Git metadata. Digests detect changes to the local files. The independent inventory entry point is `python -I -B -S tools/verify_release.py`.

| Command | Expected observation |
|---|---|
| `demo` | In Fig. S7 the mode selects −0.875 m and the window selects +0.500 m. Their window masses are 0.305 and 0.585. The latter pick meets the half-metre criterion but increases the summed length error from 1.000 to 1.750 m. |
| `sites` | The ranking rule applied to three invented movable contacts selects SYNTH-A and SYNTH-C under a supplied quota of two. Six locked contacts are ineligible. |
| `test` | All 34 standard-library tests pass, including quota limits, ties and exclusion of outcome fields. |
| `tolerance` | WIN and BOX each use three decision radii and three scoring tolerances. The 1 m decision windows can reach the edge of the supplied support. |
| `trace` | The separate irregular-grid exercise has 15 paths per rule and three selected sites in total per rule. Its one-third allocation differs from `sites`. |

The section 6.1 competition example in `demo` gives expected matched F1 of 0.500 and 0.875. It deliberately omits the displacement and unique-target constraints. See the [worked tutorial](TUTORIAL.md) for the calculations and [method map](METHOD_MAP.md) for the correspondence with the article.

## Optional numerical and neural examples

For a clean installation, create the virtual environment **beside** the checkout. Commands below use Windows PowerShell and CPython 3.10 on x64. On Linux or macOS replace `..\contact-env\Scripts\python.exe` with `../contact-env/bin/python`. The operating system and interpreter must have compatible binary wheels. Installation requires a package source. After installation all commands work offline.

~~~powershell
python -m venv ..\contact-env
$python = "..\contact-env\Scripts\python.exe"
& $python -I -B -m pip install --only-binary=:all: -r requirements.txt
& $python -I -B run.py implementation
~~~

The numerical example uses NumPy and SciPy. It starts with artificial logits and supplied score vectors. Expect 36 reconstructed paths to agree with an exact rational implementation and `coverage_repetition_and_thin_threshold` to be `passed`.

To run the additional forward pass, use the same interpreter. This second dependency list includes the first one.

~~~powershell
& $python -I -B -m pip install --only-binary=:all: -r requirements-forward.txt
& $python -I -B -m pip check
& $python -I -B run.py forward
~~~

The forward pass uses pandas and PyTorch on one CPU thread. No GPU, optimiser, pretrained weights, private scaling parameters, field data or external service is used. Expect two selected contacts and one unchanged sequence. At both selected contacts the point mode, posterior window, boundary window and direct hit score propose rows **29, 28, 23 and 18**, respectively. These are fixture checks, not a ranking of methods. Exact floating-point outputs can vary across libraries and hardware. See the [forward walkthrough](FORWARD.md) for intermediate values, arrays and checks.

## What can be reproduced

The software covers the placement logic, candidate construction, order checks, matching, thin-interval guard, a score-independent ranking procedure and an illustrative neural forward pass. The real coefficients, fitting records, field logs, interpretations, per-site historical plans, bootstrap draws and multistage production workflow are absent. No command reconstructs the empirical tables or confidence intervals. The [method map](METHOD_MAP.md) explains what can be checked independently.



The [input guide](notes/features.md) describes the 40 network channels. The [contact feature specification](FEATURES.md) describes all 174 position-head inputs. The [forward walkthrough](FORWARD.md) explains the optional network example. The [provenance record](provenance.json) identifies the components used.

## Licence and attribution

Copyright (c) 2026 guanzheng zuo. The [MIT License](LICENSE) covers the original software and synthetic examples. The ASRF components retain their [upstream MIT notice](third_party/ASRF_LICENSE.txt). See [attribution and changes](THIRD_PARTY.md) and [licence scope](RIGHTS.md).

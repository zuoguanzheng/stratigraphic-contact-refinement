# Stratigraphic subdivision from well logs

[Whole-well example](WHOLE_WELL.md) · [Allocation and statistics](ALLOCATION.md) · [Tutorial](TUTORIAL.md) · [Inputs and outputs](USER_GUIDE.md) · [Paper to code](METHOD_MAP.md) · [MIT licence](LICENSE)

**Follow a contact from a log response to a stratigraphic pick.** The examples show how moving one boundary changes the two adjoining intervals. Start with an eight-unit synthetic well or compare two depth choices on a single probability grid.

![The synthetic U5 interval shifts 1.75 m downhole without changing length. Protection restores both contacts within half a metre of their reference depths.](thin-unit.svg)

The reference top and base of U5 are at 514.000 and 515.625 m. The second pass places them at 515.750 and 517.375 m. Checking both boundaries catches an error that a length comparison misses. The guard returns the two picks to 514.250 and 515.500 m.

## Paper and authors

*Automated stratigraphic subdivision from multichannel well logs with order-preserving contact refinement*

Guanzheng Zuo<sup>1,2</sup>, Chengwu Xu<sup>1,2,*</sup>, Hongyu Yu<sup>3</sup>, Hongyu Li<sup>1,2</sup> and Zihan Cao<sup>1,2</sup>

1. State Key Laboratory of Continental Shale Oil, Unconventional Oil and Gas Research Institute, Northeast Petroleum University, Daqing 163318, China
2. Unconventional Oil and Gas Research Institute, Northeast Petroleum University, Daqing 163318, China
3. Fifth Oil Production Plant, Daqing Oilfield Co. Ltd., Daqing 163513, China

<sup>*</sup> Corresponding author: Chengwu Xu

**Software v0.4.0** includes the [interactive well report](WHOLE_WELL.md#run-the-example) in English and Chinese. The [Zenodo archive for v0.3.0](https://doi.org/10.5281/zenodo.25518514) predates that report. All examples use synthetic inputs and prescribed coefficients. The [method map](METHOD_MAP.md) identifies the calculations readers can check and the field results that require restricted data.

## Start with the whole well

Install [the forward dependencies](#optional-numerical-and-neural-examples) in an environment outside this directory. Use that environment's Python from the repository root. Save the report beside the checkout.

~~~sh
python -I -B run.py well-check
python -I -B run.py well-report > ../well.html
python -I -B run.py whole-well | python -I -B -S check_whole_well.py
~~~

Open `well.html` in a browser. Use the language button for English or Chinese. For Windows PowerShell 5.1 use the [explicit UTF-8 export](WHOLE_WELL.md#run-the-example). The independent check reads JSON from standard input and uses only the Python standard library.

## Allocate adjustments across wells

For Algorithm 2, use [the allocation guide](ALLOCATION.md) and the [development settings](workflow_settings.json). The new routines accept admissible candidates, locks and scores supplied by the caller. Check how a fixed quota differs from a cap, how two adjacent picks constrain one another, and how to pool and resample counts by physical well. No model training or field data are needed for the example. Install the numerical dependencies in requirements.txt first.

~~~sh
python -B allocation.py allocation_example.json
python -B -m unittest -v test_allocation
~~~

## Try it in under a minute

From the repository root, run the following commands with Python 3.10 or later. No third-party packages are required for these checks.

~~~sh
python -I -B -S run.py demo
python -I -B -S run.py tolerance
python -I -B -S run.py test
~~~

In the worked example, the point mode is 0.875 m shallower than the origin and the window pick is 0.500 m deeper. The second pick meets the half-metre criterion even though the summed error in the adjoining lengths increases. The tests check these results and the edge cases described below.

![On a synthetic probability grid, MAP selects the tallest bar at −0.875 m and WIN selects a window centred at +0.500 m.](contact-window.svg)

Each shaded window covers nine samples. Its centre changes with the decision rule. The plot uses [the probability grid](example.json) and the reported values from `demo`. The missing 0.110 probability represents no local match.

## Standard-library commands

~~~sh
python -I -B -S run.py verify
python -I -B -S run.py sites
python -I -B -S run.py trace
~~~

The scripts read only supplied files and write results to the terminal. Keep saved output, caches and environments outside the checkout. Every `run.py` command checks the exact inventory and digests first. A new file or a changed file stops the command. The check ignores the top-level Git metadata. Digests detect changes to the local files. The independent inventory entry point is `python -I -B -S tools/verify_release.py`.

| Command | Expected observation |
|---|---|
| `demo` | In the synthetic example the mode selects −0.875 m and the window selects +0.500 m. Their window masses are 0.305 and 0.585. The latter pick meets the half-metre criterion but increases the summed length error from 1.000 to 1.750 m. |
| `sites` | The ranking rule applied to three invented movable contacts selects SYNTH-A and SYNTH-C under a supplied quota of two. Six locked contacts are ineligible. |
| `test` | All 34 standard-library tests pass, including quota limits, ties and exclusion of outcome fields. |
| `tolerance` | WIN and BOX each use three decision radii and three scoring tolerances. The 1 m decision windows can reach the edge of the supplied support. |
| `trace` | The separate irregular-grid exercise has 15 paths per rule and three selected sites in total per rule. Its one-third allocation differs from `sites`. |

The matching competition example (legacy `demo` key `matching_example_6_1`) gives expected matched F1 of 0.500 and 0.875. It deliberately omits the displacement and unique-target constraints. See the [worked tutorial](TUTORIAL.md) for the calculations and [method map](METHOD_MAP.md) for the correspondence with the article.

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

The software covers the placement logic, candidate construction, order checks, matching, thin-interval guard, a score-independent ranking procedure and two illustrative neural examples, including selective updates and interval reconstruction in one synthetic well. The real coefficients, fitting records, field logs, interpretations, per-site historical plans, bootstrap draws and field-specific proposal generators are absent. No command reconstructs the empirical tables or confidence intervals. The [method map](METHOD_MAP.md) explains what can be checked independently.

The [input guide](notes/features.md) describes the 40 network channels. The [contact feature specification](FEATURES.md) describes all 174 position-head inputs. The [forward walkthrough](FORWARD.md) explains the optional network example. The [provenance record](provenance.json) identifies the components used.

## Licence and attribution

Copyright (c) 2026 guanzheng zuo. The [MIT License](LICENSE) covers the original software and synthetic examples. The ASRF components retain their [upstream MIT notice](third_party/ASRF_LICENSE.txt). See [attribution and changes](THIRD_PARTY.md) and [licence scope](RIGHTS.md).

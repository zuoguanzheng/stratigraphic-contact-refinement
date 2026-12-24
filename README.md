# Automated stratigraphic subdivision from well logs

**Version 0.4.0** · [MIT licence](LICENSE) · [Tutorial](TUTORIAL.md) · [Inputs and outputs](USER_GUIDE.md) · [Methods and code](METHOD_MAP.md)

Companion software for *Automated stratigraphic subdivision from multichannel well logs with constraints on unit order*.

How does moving one contact change the intervals assigned to its two neighbouring units? Follow [one synthetic well](WHOLE_WELL.md) from eight log curves to eight ordered units. Inspect the seven contacts, compare alternative picks and see what happens when both ends of a thin unit move together.

The [offline report](WHOLE_WELL.md#run-the-example) lets you switch between ten paths and examine contact errors alongside interval lengths. In one path the length of unit U5 is exact even though its top and base are each 1.75 m too deep.

All inputs and model coefficients are artificial. The field data, fitted parameters, training pipeline, historical selection policies and empirical estimates are excluded. The [method map](METHOD_MAP.md) describes the correspondence to the manuscript. The [archived DOI](https://doi.org/10.5281/zenodo.25518514) identifies **v0.3.0** only. That version predates the whole-well example.

## Start with the whole well

Install [the forward dependencies](#optional-numerical-and-neural-examples) in an environment outside this directory. Use that environment's Python from the repository root. Save the report beside the checkout.

~~~sh
python -I -B run.py well-check
python -I -B run.py well-report > ../well.html
python -I -B run.py whole-well | python -I -B -S check_whole_well.py
~~~

Open `well.html` in a browser. Use the language button for English or Chinese. For Windows PowerShell 5.1 use the [explicit UTF-8 export](WHOLE_WELL.md#run-the-example). The independent check reads JSON from standard input and uses only the Python standard library.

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

The scripts read only supplied files and write results to the terminal. Keep saved output, caches and environments outside the checkout. Every `run.py` command checks the exact inventory and digests first. A new file or a changed file stops the command. The check ignores the top-level Git metadata. Digests detect changes to the local files. The independent inventory entry point is `python -I -B -S tools/verify_release.py`.

| Command | Expected observation |
|---|---|
| `demo` | In Fig. S7 the mode selects −0.875 m and the window selects +0.500 m. Their window masses are 0.305 and 0.585. The latter pick meets the half-metre criterion but increases the summed length error from 1.000 to 1.750 m. |
| `sites` | The ranking rule applied to three invented movable contacts selects SYNTH-A and SYNTH-C under a supplied quota of two. Six locked contacts are ineligible. |
| `test` | All 34 standard-library tests pass, including quota limits, ties and exclusion of outcome fields. |
| `tolerance` | WIN and BOX each use three decision radii and three scoring tolerances. The 1 m decision windows can reach the edge of the supplied support. |
| `trace` | The separate irregular-grid exercise has 15 paths per rule and three selected sites in total per rule. Its one-third allocation differs from `sites`. |

The matching competition example in Supplement S23 (legacy `demo` key `matching_example_6_1`) gives expected matched F1 of 0.500 and 0.875. It deliberately omits the displacement and unique-target constraints. See the [worked tutorial](TUTORIAL.md) for the calculations and [method map](METHOD_MAP.md) for the correspondence with the article.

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

The software covers the placement logic, candidate construction, order checks, matching, thin-interval guard, a score-independent ranking procedure and two illustrative neural examples, including selective updates and interval reconstruction in one synthetic well. The real coefficients, fitting records, field logs, interpretations, per-site historical plans, bootstrap draws and multistage production workflow are absent. No command reconstructs the empirical tables or confidence intervals. The [method map](METHOD_MAP.md) explains what can be checked independently.

The [input guide](notes/features.md) describes the 40 network channels. The [contact feature specification](FEATURES.md) describes all 174 position-head inputs. The [forward walkthrough](FORWARD.md) explains the optional network example. The [provenance record](provenance.json) identifies the components used.

## Licence and attribution

Copyright (c) 2026 guanzheng zuo. The [MIT License](LICENSE) covers the original software and synthetic examples. The ASRF components retain their [upstream MIT notice](third_party/ASRF_LICENSE.txt). See [attribution and changes](THIRD_PARTY.md) and [licence scope](RIGHTS.md).

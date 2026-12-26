# User guide

## Pick a calculation

Use the [installation commands](README.md) from a clean checkout. The entry point takes one command name and no data paths. `-I` isolates Python from the user site and Python environment variables, `-B` suppresses bytecode writes and `-S` omits site packages. Omit `-S` for `implementation`, `forward`, `whole-well`, `well-check` and `well-report`. Use `python -I -B -S run.py --help` to list commands.

| Question | Command | Input supplied by the example | Output to inspect |
|---|---|---|---|
| Are the files intact? | `verify` | Local manifest and checkout | `verified` excludes the manifest itself |
| Why do the two depths differ? | `demo` | Invented position masses and geometric offsets | `figure_S7` and `matching_example_6_1` |
| How are sites chosen without using scores? | `sites` | Nine invented sites and one explicit quota | `selected_indices_in_input_order` and `selected` |
| How do decision radius and scoring tolerance differ? | `tolerance` | Hand-written frozen posterior and boundary scores | 18 rows; see [finite-support interpretation](CROSS_TOLERANCE.md) |
| Are the arithmetic and exceptional cases covered? | `test` | Five standard-library test modules | 34 tests followed by `OK` on standard error |
| How does the irregular-grid example handle ties and failures? | `trace` | Fixed rational evidence | `well_seeds` and the per-arm action ledger |
| Does the floating-point path agree with the rational reference? | `implementation` | Regular artificial signals and scores | `reconstructed_paths_compared` and `one_edited_example` |
| Can the architecture produce trajectories from curves? | `forward` | Invented observations and fixed artificial coefficients | `records`, including legal menus, probabilities, objectives, rows and whole-path matches |
| How does subdivision change through two passes? | `whole-well` | Eight synthetic curves and prescribed coefficients | `audit.selective_rounds`, `arms` and `reference.intervals` |
| Do the whole-well decisions agree with the fixture? | `well-check` | Fixed synthetic expectations and behavioural checks | Eleven tests |
| Can I inspect individual picks and layers? | `well-report` | Same single-well calculation | Self-contained HTML with ten paths, in English and Chinese |

See [the whole-well walkthrough](WHOLE_WELL.md) for exporting the page and checking the JSON independently. The key `matching_example_6_1` in `demo` retains the name used by older software releases. The key `figure_S7` also retains its original name. It contains the two synthetic picks discussed in Section 6.1 and illustrated in the [depth comparison](contact-window.svg).

## Read a forward record

`support` and `legal_including_origin` contain native row numbers. The vectors `posterior`, `boundary` and `direct_hit` align with `support`. Add `no_match` to the sum of `posterior` to recover one. Direct sigmoid scores are individual responses and need not sum to one. The legal centre menu is narrower than the probability support. Candidate objective scores align with `score_rows`. A selected contact cannot stay at its origin.

Under `matching`, entries of `truth` contain a run number, two directed class codes and a native depth row. Each `hits` entry pairs a reference index with a predicted native row. Keys `025`, `050` and `100` denote inclusive tolerances of 0.25, 0.50 and 1.00 m. The indices in `complete` refer to the common `thin` list. Each arm has its own predicted count. The optional guard can return moves to their original rows. See the [full walkthrough](FORWARD.md).

## Environment and execution

The exact examples use CPython 3.10 or later. The optional implementation and neural checks were exercised on Windows x64 with CPython 3.10. The numerical layer uses NumPy 1.26.4 and SciPy 1.15.3. The additional forward layer uses pandas 2.3.3 and PyTorch 2.11.0 on CPU. The [tested environment](environment-windows.txt) records the installed package versions for that run. It is a platform-specific inventory. Use the two short requirements files for installation. Binary wheels may differ across platforms.

The exact examples need only a CPU and the Python standard library. The `forward` command processes three 48-row sequences separately. The whole-well example uses a single 172-row profile. Both use one PyTorch CPU thread. Reserve disk space for the numerical libraries and PyTorch, which are much larger than the example. No training hardware or network service is required at runtime. The examples are deliberately small and do not benchmark deployment cost.

## Failures

Success returns exit status zero. The `test` and `well-check` commands send test summaries to stderr. The `well-report` command emits HTML. Other calculations emit JSON. A nonzero status indicates an invalid command, changed checkout, missing dependency, failed assertion or numerical mismatch. A list of unexpected or missing files can be diagnosed by comparing the folder to `manifest.json`. Check for local caches first. Restore a verified copy if a tracked file differs. Keep the environment and redirected output outside the checkout. Do not edit the manifest to clear a failure.

If an optional import fails, check the interpreter and its installed packages with `python -I -B -m pip check`. For `forward` and the three whole-well commands, use the environment containing `requirements-forward.txt`. For mismatched results, record the command, package versions, operating system and first failing condition. Retain the original input files.

## Separate command-line utilities

The [allocation and inference guide](ALLOCATION.md) gives the input fields for allocation.py and paired_counts.py, including a minimal count table and a worked [two-path example](allocation_example.json). These scripts take explicit inputs independently of run.py. Use synthetic data to check installation. Real analyses require your own contact candidates or paired counts.

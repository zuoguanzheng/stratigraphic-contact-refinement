# From the paper to the code

*Automated stratigraphic subdivision from multichannel well logs with order-preserving contact refinement* asks where adjacent units should meet and how a changed boundary affects the rest of the well. Begin with [one complete synthetic profile](WHOLE_WELL.md). Each row below distinguishes an executable calculation from the field evidence reported in the article.

| Manuscript location | Calculation and source | What the reader can check |
|---|---|---|
| Sections 2.1–2.2 | [Artificial channels](whole_well.py) and [input features](implementation/features.py) | Eight curves become 40 network channels. The observations and unit names are invented. Field logs, preprocessing records and well rosters are excluded. |
| Sections 3.1–3.2, Figs. 3–4 | [ASRF](implementation/_asrf_model.py), [decoding](implementation/_asrf_decode.py), [geometry](implementation/_contact_geometry.py), [features](implementation/feature_assembly.py) and [heads](implementation/contact_head.py) | `forward` and `whole-well` run the network with prescribed coefficients. Inspect the decoded order, admissible depths, 174 head inputs and local scores. Fitted parameters and training are outside the examples. |
| Section 3.3, Algorithm 1, Fig. 5 | [Decision rules](implementation/decision.py), [readout](readout.py) and [independent arithmetic](mechanism.py) | `demo` reproduces the synthetic calculation in Section 6.1. `whole-well` shows why a row outside the movement limit can still affect the window score. The field example in Fig. 5 is not distributed. |
| Sections 3.4, 4.2 | [Reconstruction](implementation/decision.py), [assignment](implementation/interfaces.py) and [counts](implementation/metrics.py) | Rebuild an ordered path, match directed contacts one-to-one and compute F1. `implementation` also checks maximum cardinality. Well-level resampling requires the original paired outputs. |
| Sections 4.1, 5.1–5.2, Table 2 | [Two-pass example](whole_well.py) and [terminal guard](implementation/thin.py) | Trace a changing set of candidates and returns to the original picks. The quotas and ranking in this teaching example are artificial. Historical full workflows, including the exploratory variants and P11, cannot be recovered from these files. |
| Sections 4.3, 5.5, 6.1, Fig. 7, Table 5 | [Interval lengths](whole_well.py) and [fixed-neighbour example](mechanism.py) | `whole-well` measures all six bounded intervals after simultaneous edits. `demo` holds the neighbouring boundaries fixed. These denominators answer different questions. Both use along-hole measured depth. |
| Sections 4.4, 5.3, Fig. 6, Table 3 | [Ranking](implementation/site_ranking.py), [site example](site_example.py) and [four rules](implementation/decision.py) | `sites` uses an invented quota with the score-independent ranker. `whole-well` moves the same five eligible contacts under all four rules. Historical site lists and the optional numerical near-tie exception are absent. |
| Sections 4.5, 5.4, Table 4 | [Radius sweep](cross_tolerance.py) | `tolerance` holds artificial scores and their finite support fixed while changing the decision and evaluation radii separately. |
| Section 5.6 and Fig. 8 | No spatial records | The spatial residuals compare ASRF with selective A0 in field wells. They cannot be inferred from synthetic MAP and WIN paths. |
| Section 6.2 | [Competition](competition.py) | The `demo` key `matching_example_6_1` retains its earlier name. It gives exact expectations when two predictions can compete for a match. The single-well example uses unique unit pairs. |
| Section 6.3 | No cohort analysis | The synthetic cases do not assess transfer to new wells, calibration, selection bias or field performance. |

## Allocation and paired counts

[Algorithm 2 and the allocation guide](ALLOCATION.md) describe the dependencies of the 25 development checkpoints. The [settings](workflow_settings.json) give decision thresholds, group sizes, alternatives and caps. The separate [allocator](allocation.py) combines the three views at a contact, compares restricted and full window support, solves constrained selections on supplied candidate sets and computes the final utility. The caller supplies updated eligible alternatives, upstream scores and locks. The [paired counts utility](paired_counts.py) takes already frozen counts at one tolerance and keeps every seed for the same well together during resampling. The [unit tests](test_allocation.py) use only invented inputs. The historical models, field decisions and well-level data remain restricted.

## Comparing examples

The irregular-grid `trace` and regular-grid `implementation` exercises use a one-third allocation. The shorter `forward` example and `sites` use an invented two-of-three quota. The new `whole-well` example has two separate branches. One forces five edits per rule. The other accepts at most two edits followed by at most one. The latter illustrates how a decision changes later choices and cannot serve as an equal-budget comparison with the first branch.

Only MAP and WIN share the same position posterior. BOX uses boundary scores and HIT uses a separate direct response. Common sites and legal centres do not force common directions or distances. No synthetic result estimates the performance of a fitted field model.

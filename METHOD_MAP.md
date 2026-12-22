# What the repository verifies

The article studies a fixed sequence of named contacts. A change in location can change both a tolerance hit and the lengths of two neighbouring units. The software separates the choice of a site, the choice of a depth and the assignment of whole-well matches.

| Article location | Code and example | Limit of reproduction |
|---|---|---|
| Sections 2.1–2.2 and S4 | [Curves](implementation/features.py), [ASRF](implementation/_asrf_model.py), [decoder](implementation/_asrf_decode.py), `forward` | Invented signals and quality category. All model coefficients are assigned by the example. |
| Sections 3.1–3.2 and S4.5 | [Geometry](implementation/_contact_geometry.py), [features](implementation/feature_assembly.py), [heads](implementation/contact_head.py), `forward` | Same class definitions and feature operations. No learnt centres, spreads or trained parameters. |
| Section 3.3 and Fig. S7 | [Readout](readout.py), [independent sweep](mechanism.py), `demo` | Reproduces a synthetic numerical example. The local score is model-conditional. |
| Sections 3.4, 4.1 and S11 | [Archived ranker](implementation/site_ranking.py), [four rules](implementation/decision.py), `sites` and `forward` | Uses an invented quota and catalogue. Historical site lists and the optional numerical near-tie exception are absent. |
| Sections 3.4, 4.2 and S4.6 | [Event extraction and assignment](implementation/interfaces.py), [count audit](implementation/metrics.py), `implementation` | Runs matching and checks maximum cardinality. No field bootstrap intervals are recomputed. |
| Section 4.3 and S20 | [Adjacent lengths](mechanism.py), `demo` | Synthetic fixed-neighbour geometry only. No true stratigraphic thickness is inferred. |
| Section 4.4 and S17 | [Guard](implementation/thin.py), `implementation` and `forward` | Terminal guard on artificial paths. The multistage workflow and its selection policy are absent. |
| Section 6.1 | [Competition](competition.py), `demo` | Exact expectations for a two-reference counterexample. |
| Table 2, Fig. 6a,b and Tables S8–S9 | Outside this repository | Fitted models, original inputs, choices and paired resamples are not distributed. The accompanying article reports the historical evidence. |
| Sections 4.5, 5.3, Table 3 and S21 | [Frozen WIN/BOX radius sweep](cross_tolerance.py), `tolerance` | Entirely artificial fixed scores; 1 m windows clip to frozen support. No empirical cross-tolerance scores. |
| Sections 5.4–5.5, Tables 4–5 and S22 | Outside this repository | No field adjacent-interval, full-workflow or P11 reproduction. |

## Three different constructed examples

The irregular-grid exercise (`trace`) and regular-grid cross-check (`implementation`) use a separate one-third allocation. The architecture demonstration (`forward`) and its score-free companion (`sites`) instead use the historical ranking algorithm with an invented two-of-three budget. They serve different checks. The local Fig. S7 example has no whole-well selection stage.

The examples do not estimate a statistical effect, compare trained predictors, test calibration, demonstrate field safety or validate a new cohort. The four rules agree on the sites to move within each exercise. Only MAP and WIN read the same position posterior. Direction and displacement need not agree.

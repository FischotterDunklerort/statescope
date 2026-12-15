# StateScope experiment index

**StateScope: Contract-Based Runtime Auditing of Training-Source Isolation in scikit-learn Models**

Use section and table labels to locate results across layouts. Software paths start at the source root. Record paths start at the extracted StateScope_Supplementary_Material directory. The [quick runner](../quick/README.md) accepts that directory with --archive.

| Paper | Software or method | Supplementary records and interpretation |
|---|---|---|
| Listing 1 | examples/listing_1.py | Run directly. Retain earlier state, replace it, then remove and recover its record. |
| Sections 3–4, Tables 1–4, Figures 1–2 | docs/supported_operations.md, src/audit.py, src/dmcasrc/autofact/ | evidence/methods/Formal_Operation_Semantics.md and evidence/methods/replay/native_checks.py describe the contracts and native checks. The figures illustrate the model. |
| Section 5, Table 5 | Study design | evidence/README.md explains the units. Derived queries share histories. |
| Section 6.1, Table 6 and S3 | reproducibility/quick/native_boundaries.py runs selected controls | 6.1_sources/Additional_controls.md, boundary.json, byte_controls.txt and finite_bounds.txt under 6.1_sources/ cover separate probes. |
| Appendix A, Tables A1–A3 | docs/supported_operations.md and the zero-weight quick case | evidence/base/replication/verified_raw_profiles/ and evidence/base/retained_records/contracts/ contain the profile and native tests. |
| Section 6.2.1, Table 7 | C-coverage | evidence/input/historical_path_results.csv and matched_baseline_results.csv in the same directory. Compare evidence/recount/coverage.csv. |
| Section 6.2.1, Table 8 | Supplement verify.py | evidence/recount/cross_tab.csv and seven_queries.csv distinguish intervention status and query selection. |
| Section 6.2.2, Table 9 | B-purpose illustrates the counter change | evidence/controlled/paired_history_rows.json and evidence/recount/matched_recovery.csv contain the paired observations. |
| Section 6.2.3, Table 10 | Supplement check_results.py | 6.2_history/recorder.txt covers 123 queries from 27 histories. The final predictions are a subset. |
| Section 6.2.4, S4 | Follow 6.2_history/transfer/README.md | The transfer runner reads the wheel inside StateScope-0.1.4.zip. Keep that filename beside the supplementary README.md. |
| Section 6.3.1, Table 11 | python -m statescope.reproduce_timeseries --output temporal-run.json | Compare 6.3_workflows/temporal.json. The 108 cutoff queries are included in the 648 policy queries. |
| Section 6.3.2, Table 12 | Archived workflow outcomes | evidence/base/retained_records/public_workflows/ contains the selected records. Full executions require the original inputs. |
| Section 6.3.3, Table 13 | Supplement evidence/recount.py | evidence/results/common_histories.json and extension_histories.json in the same directory cover external comparisons. |
| Section 6.4, Table 14 | C-memory | 6.4_cost/linux/runs.jsonl contains 90 Debian processes. Use 6.4_cost/linux_rss.py on Linux for fresh measurements. |
| Figure 3 and Appendix B, Tables B1–B2, Figure B1 | WSL2 performance and scaling | Start with evidence/performance/matched_summary.json and evidence/README.md for the scaling records. Keep Debian and WSL2 measurements separate. |
| S1–S2 | Phase and persistence measurements | evidence/Supplementary_Tables/main.pdf describes the two measurement protocols. |

Run python verify.py from the supplement root to check saved records. See evidence/PROVENANCE.md for collection environments. Recounting does not repeat training or timing. The [time-series guide](../timeseries/README.md) covers fresh forecasting runs.

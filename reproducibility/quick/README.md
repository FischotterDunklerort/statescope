# Quick checks

Follow the [commands](../../REPRODUCIBILITY.md) from the source root. The four core checks exercise Listing 1, zero-weight solver participation, a counter edit and the omission of a verified origin after fitting. These examples illustrate individual mechanisms.

With --archive pointing to the extracted supplement, two additional checks run.

* Table 7 counts PASS, VIOLATION and UNKNOWN in that order. It matches five votes per query, checks explicit graph agreement, and selects one complete prediction per history. The final predictions form a subset of all queries.
* Table 14 reports median peak MiB, interquartile range, paired median difference in MiB and paired median ratio. Pairing uses the same dataset and block. The native row has zero difference and unit ratio.

Read quick_report.md for individual statuses, quick_results.json for expected and observed values, execution_environment.json for dependencies and thread limits, and evidence/ for case details. In core mode the saved-record checks are skipped. The optional native_boundaries.py script writes six native controls under verification/native-participation in a fresh source tree.

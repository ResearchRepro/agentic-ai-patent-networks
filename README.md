# MLWA R5 reproducibility supplement (working revision)

Inputs: the original GitHub_Update_Final.zip and precision_validation_sample_v2.csv supplied by the authors. Raw Lens records and the full audit text are deliberately not redistributed here. Confirm permissions before public deposit, including for derived identifiers and labels.

Run in a Python environment with the pinned packages listed below. Commands (replace input paths as appropriate):

python run_r5.py --archive GitHub_Update_Final.zip --audit precision_validation_sample_v2.csv --out results --B 10000
python audit_reconcile.py --archive GitHub_Update_Final.zip --audit precision_validation_sample_v2.csv --out results
python run_semantic.py --archive GitHub_Update_Final.zip --out results
python extra_checks.py --archive GitHub_Update_Final.zip --out results
python bootstrap_semantic.py --archive GitHub_Update_Final.zip --out results --B 10

The first script writes preliminary audit output (197 matching rows). The reconciliation script supersedes it using title/applicant matching for duplicate identifiers, retaining 199 original judgments. The released summary.json in this package has been updated with the definitive 199-row reconciliation. The author confirmed that one duplicate reduced the original target of 200 to 199 distinct audit records. No extra judgment was imputed. The audit ID reconciliation table is a derived table, not a new annotation.

semantic_consensus_counts.npz records pairwise co-assignment counts over 15 partitions; divide by 15 for agreement proportions. Check the array keys and term order from the file. The bootstrap fixes the retained vocabulary. The portfolio-stratified permutation holds complete term profiles intact within coarse size/multiplicity strata; it does not preserve exact within-applicant topic portfolios. Cramer's V is descriptive for the fractional matrix; the interval is a conditional block-bootstrap sensitivity interval. The equal-probability HHI null is a reference model, not an industrial concentration benchmark. Greedy modularity, not Leiden or Infomap, is the graph alternative implemented here.

Before submission: resolve the audit count, confirm data redistribution permissions, verify Lens snapshot/retrieval metadata, and check author and reference information. This package is not evidence that these administrative checks have occurred.


### Confirmed retrieval metadata
The Lens.org export was retrieved in August 2025. The previous manuscript reference to August 2026 was a typographical error. The publication window remains 1 January 2023 to 17 August 2025; exact extraction day and database version/snapshot were not recorded. All numerical results and code are unchanged by this metadata correction. Raw Lens records are excluded from this new derived package.

# SM1 evaluation results

The existing JSON/CSV files and `protocol_v1.json` are the original observed SM1 results (metric version 1). Do not overwrite or relabel them.

## Final CPU-only correction (metric version 2)

The evaluator now returns zero for unmatched clDice/boundary structure, including one empty support, and NaN only for two empty structural supports. Undefined intervals are explicitly distinguished from defined intervals containing zero; paired results retain the count of undefined bootstrap resamples. Precision/recall and thin-metric ratios remain undefined where their denominator is actually zero. The primary benchmark is the clean test set (1,093 crops / 195 photos). Standard and strict remain secondary.

Retrieve the original Kaggle output `sm1_eval.zip` from Shahin and extract it to a new directory. Its `eval/` folder must contain `summary.json` and the model/split `per_image_thr*.csv` files. The repository has only summary tables, not these per-image counts.

Run from the repository root (replace `PATH_TO_EXTRACTED_ARCHIVE/eval` with the actual directory):

```sh
python scripts/clean_rescore.py --out "PATH_TO_EXTRACTED_ARCHIVE/eval" --pairs-from results/sm1/clean_rescore.json --report results/sm1/clean_rescore_v2.json --protocol results/sm1/protocol_v2.json --standard-table results/sm1/sm1_standard_table_v2.csv
```

This reuses the 21-model roster, 14 paired comparisons, original validation thresholds and exclusion lists. It verifies the count CSVs against their recorded ordered image manifests, recomputes all eight pooled metrics and paired intervals, and records the new scorer and old source evaluator separately. No new model predictions are made. Check that the source summary matches the original SM1 run and that nonempty-test F1 results are unchanged. Review any structural metric or verdict changes, update the report tables if needed, and commit the three version-2 outputs. Protocol v2 is not frozen until this has actually been run and checked.

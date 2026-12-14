# Submission checks

Reference date 14 December 2026. These checks describe the archived submission. Executing the project again updates the run metadata and verification report. This record remains unchanged.

| Check | Observed outcome |
|---|---|
| Environment | Python 3.12.14, Linux x86-64, pinned dependencies installed and pip dependency check passed |
| Main experiment | Four pipelines, five training folds each and four final refits. No identical normalized text in both primary partitions |
| Sensitivity | Twelve SVM fits on three disjoint samples. Each comparison uses its own common holdout. Primary IDs excluded |
| Repetition | An independent full run from an extracted project produced identical SHA-256 values for all 12 deterministic result files, including CV, per-class results, predictions, memberships and extension scores |
| Software tests | 38 passed, 0 failed, 0 skipped. The suite passed before and after retraining |
| Notebook | All 13 code cells executed in order. A fresh validation fold matched the archived score. The last cell ran the verifier |
| Predictions | Single-text, interactive and six-example modes exercised. The example about passing an exam returned joy |
| Verification | Normal and strict archive checks passed. The primary test labels and selected classifier agreed with the source and CV rule. Every saved pipeline reproduced its prediction column |
| Negative checks | In isolated copies the verifier rejected a changed metric, missing metrics file, altered prediction, modified split and wrong input file. It refused to refreeze an existing record. An edited Word accuracy cell also failed comparison |
| Paper | 15 rendered pages inspected. The optional DOCX check covered 264 entries in tables I–X and all seven research images. Every table entry was also located in the corresponding PDF page |
| Figures | 17 PNG figures at 300 dpi, each accompanied by a vector PDF. The university seal on the cover is from the original report |

## Interpretation

The repeated run verifies this submission. It cannot establish the historical experiment’s exact records. Its original confusion matrix had two more correct SVM classifications. The differences remain unresolved. See [the field-by-field comparison](milestone_comparison.csv) for the 115 historical entries, including all 36 SVM matrix counts. Each historical absolute gap uses the new unrounded value and the published historical value. The accuracy unit is percentage points.

The notebook is supplied with outputs from the reference environment. It defaults to reading the main experiment, replaying one validation fold, checking all saved predictions for the selected pipeline and running independent verification. The full retraining command was executed separately.

No punctuation or emoji comparison was possible because every source message contains only lowercase English letters and spaces. No independent external test corpus was used. CPU time and byte serialization can change between runs. Windows and macOS activation instructions are provided for convenience. The experiments were executed on Linux.

## Separate paper copies

The following digests identify the submitted files. Re-exporting the documents can change the bytes.

- PDF SHA-256 `86c87cf8494222459f5d1290e7f353ab5cc104fc9e56e42a29a3473ccd638d10`
- DOCX SHA-256 `3c7c3fe41eb307fddb3f92ce6f511756261475f460527430fa29438e1cf9316b`

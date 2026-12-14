# Submission checks for both social media experiments

Reference date 14 December 2026. These checks describe the archived submission. Executing the project again updates the run metadata and verification report. This record remains unchanged.

| Check | Observed outcome |
|---|---|
| Environment | Python 3.12.14, Linux x86-64, pinned dependencies installed and pip dependency check passed |
| Main experiment | Four pipelines, five training folds each and four final refits. No identical normalized text in both primary partitions |
| Sensitivity | Twelve SVM fits on three disjoint samples. Each comparison uses its own common holdout. Primary IDs excluded |
| Repetition | An independent full run from an extracted project produced identical SHA-256 values for all 12 deterministic result files, including CV, per-class results, predictions, memberships and extension scores |
| Two-source experiment | Five feature sets on three source- and label-stratified folds. Best joint validation macro-F1 0.84680 for word and character features. The 21 development thresholds selected a margin of 0.00 |
| Two-source results | Compared the frozen primary classifier with the mixed words-only and word and character models. Fresh tests included 4,000 Kaggle messages, 622 single-emotion Reddit comments and 1,584 neutral Reddit comments |
| Replay | The two deployed models reproduced the saved predictions for all 6,206 fresh test messages. All recorded abstentions matched. The mixed words-only comparison is a training control |
| Software tests | 58 passed, 0 failed, 0 skipped. The suite includes the original 38 tests, 16 for the second experiment and four for the integrated report |
| Notebooks | All 13 primary and seven follow-up code cells executed in order. A fresh primary validation fold matched the archived score. Both notebooks ran the relevant verifiers |
| Predictions | Single-text, interactive and six-example modes exercised. The example about passing an exam returned joy |
| Verification | Normal and strict archive checks passed. The primary test labels and selected classifier agreed with the source and CV rule. Every saved pipeline reproduced its prediction column |
| Negative checks | In isolated copies the verifier rejected a changed metric, missing metrics file, altered prediction, modified split and wrong input file. It refused to refreeze an existing record. Changing a Word cell in Table IV, XII or XIV also failed comparison |
| Paper | 15 rendered pages inspected. The optional DOCX check covered the new title, 360 entries in tables I–XIV and all four research images. Every table entry was also located in the corresponding PDF page |
| Figures | 17 PNG figures at 300 dpi, each accompanied by a vector PDF. The two-source accuracy comparison adds an eighteenth PNG at 300 dpi. The university seal on the cover is from the original report |

## Interpretation

The repeated run verifies this submission. It cannot establish the historical experiment’s exact records. Its original confusion matrix had two more correct SVM classifications. The differences remain unresolved. See [the field-by-field comparison](milestone_comparison.csv) for the 115 historical entries, including all 36 SVM matrix counts. Each historical absolute gap uses the new unrounded value and the published historical value. The accuracy unit is percentage points.

Both notebooks include outputs from the reference environment. The first defaults to reading the main experiment, replaying one validation fold, checking all saved predictions for the selected pipeline and running independent verification. The full retraining command was executed separately.

The Kaggle release contains only lowercase English letters and spaces. The second study preserves punctuation in Reddit comments. Both sources contribute training data to the new model. The new tests are disjoint by normalized text. No third platform was evaluated. The 95.53% score is for the original Kaggle test only. CPU time and byte serialization can change between runs. Windows and macOS activation instructions are provided for convenience. The experiments were executed on Linux.

## Separate paper copies

The following digests identify the submitted files. Re-exporting the documents can change the bytes.

- PDF SHA-256 `3bf9d120b37b401eda00d42aa4532d831d8776798c4ed5b59789865ffd1f855b`
- DOCX SHA-256 `ffbe8a5b45b588f28a30a3d24e54a8ac622fd2a3996ada5e78166f952ece56d4`

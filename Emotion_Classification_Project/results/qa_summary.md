# Submission verification

The archived run used Python 3.12.14 on Linux x86-64. The pinned environment passed `python -m pip check`. Windows and macOS instructions are provided in the [testing guide](../README.md). Execution was verified on Linux.

## Findings

| Check | Outcome |
|---|---|
| Source and split | Kaggle Emotions v1 contained 416,809 rows. Cleaning retained 371,527 unique texts. Seed 42 selected 20,000 records. No normalized text appeared on both sides of the 16,000 / 4,000 split. |
| Training | Four pipelines shared five stratified training folds. Linear SVM led on mean validation macro-F1 (0.9428). Each pipeline was refitted on all training rows and scored on the shared holdout. |
| Reproducibility | The reorganized implementation reproduced all 10 deterministic result files byte for byte, including all row assignments, fold scores and test predictions. |
| Verification | The full verifier reconstructed the split, checked vocabulary counts, replayed all four fitted models and compared each prediction with the saved row. The strict check also matched 41 archived file digests. |
| Automated tests | 47 passed. Coverage includes input validation, text cleaning, fold isolation, scoring, raw-text prediction, repeatability and rejection of deliberately changed Word table cells. |
| Notebook | All 13 code cells ran in sequence. The notebook replays a recorded validation fold, examines training data and test errors, and runs the full verifier. |
| Prediction interface | Single-message, example and interactive modes use the same selected pipeline. The interface can display matched features and warns when none are present. |
| Report | All 15 rendered pages were reviewed. The title, 233 table entries across nine numbered tables and seven figures matched the reference. Every table cell appeared on the expected PDF page, and all 13 references were cited. |
| Graphics | The package contains 17 figures in both PNG and PDF formats, including confusion matrices for each classifier. |

## What the accuracy means

The linear SVM was correct on 3,821 of 4,000 messages (95.53%, test macro-F1 0.9498). The test set contains 3,952 messages with a form of “feel”. The SVM classified 3,800 of those correctly and 21 of the other 48 correctly. This is a descriptive breakdown of the original predictions. It cannot establish expected accuracy on arbitrary conversation.

The earlier course milestone reported 3,823 correct classifications (95.58%) and macro-F1 of 0.9502. All class counts agree, and 32 of 36 SVM confusion matrix cells match. Without the earlier row IDs and fitted vocabulary, the cause of the difference is unresolved. See the [field-by-field comparison](milestone_comparison.csv) and [verification log](verification_report.txt).

## Submitted paper checksums

Re-exporting a document can change its bytes. The following SHA-256 digests identify the separately supplied copies.

```text
7b2cf381418ae3d3697aea68a6d667b007f6fffbba667fdfcd3474cf93efc285  Final_Research_Paper.pdf
fad1ed45bd30cb47f8e86bdbf803f92d0ea1d42d21ecda7a094a5af47ef9f93b  Final_Research_Paper.docx
```

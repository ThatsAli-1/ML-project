# Submission verification

The archived run used Python 3.12.14 on Linux x86-64. The pinned environment passed `python -m pip check`. Windows and macOS instructions are provided in the [testing guide](../README.md). Execution was verified on Linux.

## Course template checklist

The page numbers refer to the submitted PDF. The Word document uses the same 11 numbered headings. The unnumbered abstract precedes Section 1.

| Template item | PDF page | Evidence in the submission |
|---|---:|---|
| Cover | 1 | University seal, department, course, title, submission statement, all three names and student IDs, and supervisor |
| 1. Introduction/Background | 2 | Why distinguishing emotions matters, how short messages complicate the task and what the study adds |
| 2. Literature Review | 3 | Methods, strengths and limitations of prior work, differences in label sets and the need for a comparison on identical records |
| 3. Problem Statement and Objectives | 3 | Six-label prediction task, class imbalance, model selection, comparison with the milestone and error analysis |
| 4. Methodology and Proposed Solution | 4 | Workflow, conflict handling, TF-IDF equation, fold isolation, Géron’s checklist and the saved prediction pipeline |
| 5. Experiments and Dataset | 5–6 | Kaggle v1 provenance, data audit, class counts, split, classifiers, fixed parameters and software environment for a single experiment |
| 6. Final Results and Analysis | 7–13 | Validation, baseline and test scores, confusion matrices, performance by class, historical comparison, error explanations and limitations |
| 7. Project Outcomes | 13 | Four listed outcomes, concluding interpretation and future work |
| 8. Reference | 14 | Thirteen numbered sources cited in the text, including the dataset and earlier team report |
| 9. Team Roles | 14 | Group Member and Role table with the responsibilities of all three members |
| 10. Appendix | 15 | Direct link to the executed notebook in Colab, location of the complete source ZIP, file guide, four labeled excerpts with source row IDs, and verification and reproduction commands |
| 11. Proof of Adherence to Ethics and Integrity | 15 | Attribution of prior work and quotations, limits on redistribution and personal inference, disclosure of ChatGPT and Codex use, and independent checks of the computed scores |

The [paper checker](../report_generation/check_paper.py) verifies the heading order, roster, outcomes list, citations, role assignments, appendix paths and samples, and presence of the integrity disclosures. The full [results verifier](../verify_results.py) checks the excerpts against the original CSV and recomputes the decision gaps. The checks establish traceability of this submission. They do not issue an originality certificate or determine institutional approval of AI use.

## Findings

| Check | Outcome |
|---|---|
| Source and split | Kaggle Emotions v1 contained 416,809 rows. Cleaning retained 371,527 unique texts. Seed 42 selected 20,000 records. No normalized text appeared on both sides of the 16,000 / 4,000 split. |
| Training | Four pipelines shared five stratified training folds. Linear SVM led on mean validation macro-F1 (0.9428). Each pipeline was refitted on all training rows and scored on the shared holdout. |
| Reproducibility | The reorganized implementation reproduced all 10 deterministic result files byte for byte, including all row assignments, fold scores and test predictions. |
| Verification | The full verifier reconstructed the split, checked vocabulary counts, replayed all four fitted models and compared each prediction with the saved row. The strict check also matched 41 archived file digests. |
| Automated tests | 57 passed. Coverage includes input validation, text cleaning, fold isolation, scoring, raw-text prediction, repeatability and rejection of altered Word table cells and missing template content. |
| Notebook | All 16 cells executed in order from an empty working directory with no preloaded project files. All 20 validation scores matched. The refitted SVM matched 3,200 first-fold decisions and the saved model matched 4,000 test decisions. A separate offline check with the portable file completed the score tables and sentence demo without the CSV. |
| Prediction interface | Single-message, example and interactive modes use the same selected pipeline. The interface can display matched features and warns when none are present. |
| Report | All 15 rendered pages were reviewed. The title, 233 table entries across nine numbered tables and seven figures matched the reference. Every table cell appeared on the expected PDF page, and all 13 references were cited. |
| Graphics | The package contains 17 figures in both PNG and PDF formats, including confusion matrices for each classifier. |

## Notebook execution

The saved outputs were produced in a fresh Linux Jupyter kernel. The same cells also ran with scikit-learn 1.8.0, NumPy 2.3.5 and pandas 2.2.3. The release uses the original scikit-learn 1.9.1 environment. For the notebook, the exporter checked every regenerated fold score against the original record before saving the out-of-fold predictions. The full strict verifier ran separately against the raw CSV and submitted Word document. Notebook execution does not overwrite the verification log or train a new comparison.

## What the accuracy means

The linear SVM was correct on 3,821 of 4,000 messages (95.53%, test macro-F1 0.9498). The test set contains 3,952 messages with a form of “feel”. The SVM classified 3,800 of those correctly and 21 of the other 48 correctly. This is a descriptive breakdown of the original predictions. It cannot establish expected accuracy on arbitrary conversation.

The earlier course milestone reported 3,823 correct classifications (95.58%) and macro-F1 of 0.9502. All class counts agree, and 32 of 36 SVM confusion matrix cells match. Without the earlier row IDs and fitted vocabulary, the cause of the difference is unresolved. See the [field-by-field comparison](milestone_comparison.csv) and [verification log](verification_report.txt).

## Submitted paper checksums

Re-exporting a document can change its bytes. The following SHA-256 digests identify the separately supplied copies.

```text
26b830aa47af12d5daf60aed29d603e093dc2a5b7c119b92ded7eb008c920310  Final_Research_Paper.pdf
968458ece32787bf5bd7e258da36ab8b03dfd926531da5cb640e5fbc999dcfad  Final_Research_Paper.docx
```

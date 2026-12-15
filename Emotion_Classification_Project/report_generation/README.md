# Rebuild the research paper

The submitted Word and PDF documents accompany the source archive. This folder links the paper to one set of predictions from the four fixed classifiers. Work from an untouched copy to preserve the exact figure files.

## Build and check

Run these commands from the directory containing `requirements.txt` in the [Python 3.12 environment](../README.md#1-set-up-python). They work without the raw CSV.

```bash
python verify_results.py --archive-only
python report_generation/build_paper.py --output-dir paper
python verify_results.py --archive-only --paper paper/Final_Research_Paper.docx
```

For the full check with the [Kaggle v1 CSV](../data/README.md), run

```bash
python verify_results.py --strict-reference --paper paper/Final_Research_Paper.docx
```

For PDF export, use A4 paper and install Liberation Serif, Liberation Sans and Liberation Mono. The submitted copy used LibreOffice. If its command is on the system path, run

```bash
soffice --headless --convert-to pdf --outdir paper paper/Final_Research_Paper.docx
```

Fonts and office software can affect pagination. The submitted PDF preserves the reviewed layout. The numerical values and elapsed times in the paper refer to the archived run.

## Where the numbers come from

- [submission_manifest.json](submission_manifest.json) records the configuration, software, source fingerprint, split IDs, scores, timing, wording counts and file digests. [freeze.py](freeze.py) verifies a run before creating this record and refuses to overwrite it. Training and verification leave it intact.
- [milestone.json](milestone.json) transcribes the published course milestone on pages 6–8. Table VII and Figure 7 compare those printed values with the current results. No historical model is fitted.
- [vocabulary.py](vocabulary.py) checks which terms competed at the vocabulary cutoff. [error_review.py](error_review.py) checks four selected SVM errors, using the source text and class coefficients to reconstruct score gaps.
- Table IX groups the same 4,000 predictions by wording. The full verifier recomputes these counts from the CSV. This grouping has no role in fitting or model selection.
- [build_paper.py](build_paper.py) creates the Word document with [layout.py](layout.py), [references.txt](references.txt) and the university seal from the supplied course template. [check_paper.py](check_paper.py) reads the resulting document independently and checks its title, 233 entries across Tables I–IX and seven images against the reference record. The checker also verifies the [course template structure](../results/qa_summary.md#course-template-checklist), roster, outcome list, citations, team roles, source paths, dataset samples and disclosure text. Prose and page layout were reviewed separately.

## Notebook evidence

The appendix links directly to the saved notebook in Google Colab. The notebook opens with all outputs visible. It uses numerical arrays from [replay.npz](../notebooks/replay.npz) to avoid loading version-dependent pickle files in Colab.

[export_replay.py](export_replay.py) is a maintenance tool for a verified source copy in the original environment. It repeats the fixed training folds to capture validation predictions, checks each score against the frozen record, and exports the first fold’s training vocabulary along with the selected SVM parameters and evaluation data. It does not change the study. To audit the export, run `python report_generation/export_replay.py --output replay-audit.npz` from the project directory. The exporter refuses to overwrite an existing file.

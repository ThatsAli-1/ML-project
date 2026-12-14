# How the paper connects to the analysis

The DOCX and PDF are submitted separately. This folder supplies the document generator and its evidence. The revised paper, *Emotion Classification in Social Media Text Using Machine Learning: A Comparative and Reproducible Study*, combines two recorded experiments. Training on a different corpus would require a new analysis and editorial review.

- `submission_manifest.json` freezes unrounded scores, class tables, matrices, fold scores, configuration, versions, sample IDs, timings and SHA-256 digests. The ordered split CSV also binds class, fold, partition and normalized-text digests to every ID. `freeze.py` is the one-use author tool. It verifies the candidate run before creating the reference and refuses to overwrite an existing manifest. The regular run and verification commands never call it.
- `milestone.json` transcribes the supplied CS-415 middle milestone on pages 6–8. Only historical comparisons use these measurements. The earlier experiment’s record IDs, predictions and code were unavailable.
- `qualitative.json` contains four short quotations, source positions and fitted SVM term contributions. The authors selected these errors for illustration after evaluation. `error_review.py` recomputes the decision gaps using the complete normalized messages from the original CSV. These values have no probability interpretation.
- `vocabulary_audit.json` records a supplementary inspection of the fitted training vocabulary. The verifier runs `vocabulary.py` on the training messages to check the counts independently. This diagnostic was added after the main numerical freeze. No features were changed.
- `social_reference.json` binds the Experiment 2 release and comparison chart by SHA-256. It records the original test counts with and without a form of “feel”. The main verifier recalculates these counts from Kaggle and saved predictions. `social_evidence.py` checks the follow-up files before the generator reads them.
- `../everyday/release/` contains fold scores, the development rule, predictions, source-specific metrics and the selected comment classifier. Use `python -m everyday.verify` from the project root for an offline check or `python -m everyday.replay` with the original CSV to replay 6,206 decisions for each deployed classifier.
- `build_paper.py` reads both experiments and their original figures. `layout.py` defines Word layout, `references.txt` supplies the numbered bibliography, and `kfu-000.png` is the university seal extracted from the cover of the supplied milestone.
- `check_paper.py` is invoked through the verifier’s optional `--paper` argument. It reads the actual DOCX separately from the generator and checks the title, 360 table entries and four figures. For Tables XI–XIV it calculates the displayed results from the recorded fold and row data. Narrative interpretation remains subject to editorial review.

## Rebuild the editable paper

In a freshly extracted project with the pinned environment and Kaggle CSV ready, run

```bash
python verify_results.py --strict-reference
python report_generation/build_paper.py --output-dir paper
python verify_results.py --paper paper/Final_Research_Paper.docx
```

The reference document uses Liberation Serif and Liberation Sans on A4 paper. To create a PDF, export from a word processor or use LibreOffice with those fonts installed. If the executable is on your path, run

```bash
soffice --headless --convert-to pdf --outdir paper paper/Final_Research_Paper.docx
```

Document metadata, pagination and PDF bytes may depend on fonts and the office suite. Use the separate submitted PDF for the reviewed layout. The original export used LibreOffice. The archival timing values remain in the paper after retraining because elapsed times depend on the machine.

# How the paper connects to the analysis

The DOCX and PDF are submitted separately. This folder supplies the document generator and its evidence. The paper describes a particular recorded study. Training on a different corpus would require a new analysis and editorial review.

- `submission_manifest.json` freezes unrounded scores, class tables, matrices, fold scores, configuration, versions, sample IDs, timings and SHA-256 digests. The ordered split CSV also binds class, fold, partition and normalized-text digests to every ID. `freeze.py` is the one-use author tool. It verifies the candidate run before creating the reference and refuses to overwrite an existing manifest. The regular run and verification commands never call it.
- `milestone.json` transcribes the supplied CS-415 middle milestone on pages 6–8. Only historical comparisons use these measurements. The earlier experiment’s record IDs, predictions and code were unavailable.
- `qualitative.json` contains four short quotations, source positions and fitted SVM term contributions. The authors selected these errors for illustration after evaluation. `error_review.py` recomputes the decision gaps using the complete normalized messages from the original CSV. These values have no probability interpretation.
- `vocabulary_audit.json` records a supplementary inspection of the fitted training vocabulary. The verifier runs `vocabulary.py` on the training messages to check the counts independently. This diagnostic was added after the main numerical freeze. No features were changed.
- `build_paper.py` reads the frozen record and original figures. `layout.py` defines Word layout, `references.txt` supplies the numbered bibliography, and `kfu-000.png` is the university seal extracted from the cover of the supplied milestone.
- `check_paper.py` is invoked through the verifier’s optional `--paper` argument. It reads the actual DOCX separately from the generator. Narrative interpretation remains subject to editorial review.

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

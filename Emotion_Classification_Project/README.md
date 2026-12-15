# Emotion Classification in Social Media Text Using Machine Learning: A Comparative and Reproducible Study by Ali Ahmed Albahrani, Muhanad Alsalem and Moaml Aldhneen

**King Faisal University · Computer Science, CCSIT · Machine Learning (CS-415)**

Final submission supervised by Prof. Alaa Sagheer

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ThatsAli-1/ML-project/blob/main/Emotion_Classification_Project/notebooks/Emotion_Classification.ipynb) **[Open the completed notebook](https://colab.research.google.com/github/ThatsAli-1/ML-project/blob/main/Emotion_Classification_Project/notebooks/Emotion_Classification.ipynb)**

All 16 code cells have saved outputs. To rerun them, choose **Runtime → Run all** in Colab. No file upload, API key or GPU is needed. Section 8 lets you try a sentence.

| Student | ID | Responsibility |
|---|---|---|
| Ali Ahmed Albahrani | 223010869 | Data and preprocessing |
| Muhanad Alsalem | 223012114 | Evaluation and report |
| Moaml Aldhneen | 223045372 | Modeling |

One experiment compares four fixed classifiers on the same 20,000 English messages. Each message has one label from sadness, joy, love, anger, fear and surprise. We select by mean macro-F1 across five training folds, giving every class equal weight.

| Candidate | Mean CV macro-F1 | Fold SD | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 0.0861 | 0.0000 | 34.83% | 0.0861 |
| Logistic regression | 0.9163 | 0.0054 | 93.05% | 0.9240 |
| **Linear SVM** | **0.9428** | **0.0041** | **95.53%** | **0.9498** |
| Random forest | 0.9096 | 0.0065 | 92.13% | 0.9199 |

The selected SVM matched 3,821 of 4,000 test labels. Accuracy measures agreement with this cleaned Kaggle sample. Real conversations may use different words, context or more than one emotion.

The [course template checklist](results/qa_summary.md#course-template-checklist) maps the cover and 11 sections to the corresponding PDF pages. Section 10 points to this source package, and Section 11 records data use, citations and AI assistance.

## 1. Set up Python

If you downloaded `CS415_Emotion_Classification_Ali_Ahmed_Albahrani-Muhanad_Alsalem-Moaml_Aldhneen.zip`, extract it, open `Final_Submission/02_Source_Code` and extract `Source_Code_Ali_Ahmed_Albahrani-Muhanad_Alsalem-Moaml_Aldhneen.zip` there. If you cloned the repository, run `cd Emotion_Classification_Project` from the repository root. Start all commands in the directory that contains **both** `predict.py` and `requirements.txt`.

Use 64-bit **Python 3.12**. Choose the commands for your terminal. The saved scikit-learn pipelines rely on the pinned package versions. Only load joblib files from a trusted source.

### Windows Git Bash

On Windows, extract both ZIPs to short paths to avoid the Windows path length limit. For example, extract the outer ZIP to `C:\ML` and the inner ZIP directly into `02_Source_Code`.

```bash
ls requirements.txt predict.py
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
Get-Item requirements.txt, predict.py
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If script activation is blocked, use `.\.venv\Scripts\python.exe` in place of `python` for installation and every command below.

### macOS or Linux

```bash
ls requirements.txt predict.py
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Check the download and try predictions

These commands work in a fresh copy without the original CSV. Run them before retraining.

```bash
python -m pip check
python verify_results.py --archive-only
python -m pytest tests/ -q
python predict.py --examples
python predict.py --text "I finally passed my exam after studying all night!" --explain
python predict.py --interactive --explain
```

Expect `PASS | Offline archive check` and 57 passing tests. The offline check verifies the archived file hashes and recounts the scores from saved labels and predictions. It does not reconstruct the source split. Type one sentence per line in interactive mode and use `:quit` to exit.

**Try a difficult case.** The saved SVM labels “I love you” as sadness. The matched features are `love`, `you` and `love you`. The vectorizer discards single letters, and the classifier learns word associations from this corpus. The matched terms show which features were present. They do not give confidence or the direction of each contribution. If no features match, the program warns that the label has no word evidence.

## 3. Verify and reproduce the paper

1. Download [Kaggle Emotions v1](https://www.kaggle.com/datasets/nelgiriyewithana/emotions), extract the original file to `data/text.csv` and check the [expected SHA-256](data/README.md). The dataset listing gives no explicit redistribution permission, so the raw CSV is separate.
2. Verify the downloaded copy **before training**. This checks the source, reproduces the ordered split, loads all four fitted pipelines, compares their test predictions, and verifies the archived model, timing and figure files.

```bash
python verify_results.py --strict-reference
```

3. To check the Word paper too, add its path. For the folder structure extracted directly under `02_Source_Code`, use

```bash
python verify_results.py --strict-reference --paper "../../01_Research_Paper/Final_Research_Paper.docx"
```

For a clone, use `--paper "../Final_Submission/01_Research_Paper/Final_Research_Paper.docx"`. You can also combine `--paper` with `--archive-only` without the dataset.

4. Keep an untouched copy of the submission. In a working copy, run the full comparison and verify the regenerated results.

```bash
python run_experiment.py --dataset data/text.csv
python verify_results.py
```

Expect `PASS | Research paper results verified`. The training command replaces the generated models, plots and tables. The default verifier compares the fixed split, validation scores, predictions and full-precision metrics with the frozen paper record. Timings, model serialization and plot bytes can vary across machines. Use the default verifier after refitting. Reserve `--strict-reference`, `--archive-only` and the archived figure checks for the unchanged download.

## 4. System design

We applied [Aurélien Géron’s machine learning project checklist](https://github.com/ageron/handson-mlp/blob/710bb45c445bb6789e0267faf4e5b27bbe2b4f49/ml-project-checklist.md) to the course protocol. The course specifies the four candidates and their settings, so selection compares those fixed choices without a parameter search.

| Stage | Code | What it does |
|---|---|---|
| Define and validate | [config.yaml](config.yaml), [data_loader.py](src/data_loader.py) | Define seed 42 and the six-label task. Check the source digest, schema and row count. |
| Prepare the corpus | [preprocessing.py](src/preprocessing.py) | Normalize text and exclude conflicting groups and duplicate copies. This label-based filter limits the population covered by the score. |
| Reserve the test set | [training.py](src/training.py) | Stratify the sample into 16,000 training and 4,000 test messages. Reject shared normalized texts. Save the row order and five training folds. |
| Fit features and compare | [feature_extraction.py](src/feature_extraction.py), [models.py](src/models.py) | Package normalization, word and word-pair TF-IDF and the estimator together. Fit a fresh vocabulary inside each fold. |
| Select before testing | [run_experiment.py](run_experiment.py), [training.py](src/training.py) | Pass only training rows, folds and settings to `select_model`. Then refit each candidate on the full training partition and score the shared holdout once. |
| Inspect errors | [evaluation.py](src/evaluation.py), [reporting.py](src/reporting.py), [visualization.py](src/visualization.py) | Record class scores, confusion matrices and row-level errors. The wording breakdown reuses the same test predictions. |
| Reuse and verify | [predict.py](predict.py), [verify_results.py](verify_results.py) | Load the recorded winner for raw input. Verify saved decisions against source rows and the reference report. |

### How the notebook runs

The [executed notebook](notebooks/Emotion_Classification.ipynb) opens with saved tables, charts, predictions and verification results. It reads [replay.npz](notebooks/replay.npz) locally or downloads a checksum-verified copy from a fixed commit. That file contains numerical records and model features, with no pickled estimators or raw CSV. The notebook recomputes all 20 validation scores from out-of-fold predictions and all four test confusion matrices from the held-out predictions.

When the original CSV is available locally or through Kaggle, the notebook validates its checksum, applies the project cleaner, refits the SVM on the first fold and replays all 4,000 test predictions. The refit uses the exact vocabulary selected on the 12,800 fitting rows to preserve tie choices across machines. It fits IDF anew. Any differing prediction is counted separately. If Kaggle is unavailable, the notebook labels the skipped source checks and still runs the score calculations and sentence examples.

The notebook leaves the original files unchanged. Section 3 above gives the separate commands for retraining all four candidates from the CSV. For an audit of the notebook inputs, see [export_replay.py](report_generation/export_replay.py).

## 5. Find the evidence

- [Results](results/reproducibility.md) link the study to its [source and fold assignments](results/split_manifest.csv), [fold scores](results/cross_validation.csv), [test predictions](results/predictions.csv), [class metrics](results/class_metrics.csv) and [complete scores](results/metrics.json).
- [Verification log](results/verification_report.txt) and [review summary](results/qa_summary.md) describe the checks. [Historical differences](results/milestone_comparison.csv) compare these results with the figures printed in the middle milestone. Its individual row IDs were unavailable.
- [Fitted pipelines](saved_models/) support offline predictions. [Figures](figures/) contains PNG and PDF versions. [Report instructions](report_generation/README.md) explain how to rebuild the paper from the archived numbers and images.

## Troubleshooting

| Symptom | Action |
|---|---|
| Cannot open `requirements.txt` | In Git Bash, run `find . -name requirements.txt`. Change into the matching directory that contains `predict.py`. Extract the inner ZIP first if needed. |
| Activation gives “command not found” in Git Bash | Use `source .venv/Scripts/activate` with forward slashes. |
| An import or model load fails | Check `python --version` and `python -m pip --version`. Recreate the Python 3.12 environment and install the pins. |
| The dataset hash differs | Extract an untouched v1 CSV again. Spreadsheet editors can change line endings or row order. |
| The strict check fails after training | Use `python verify_results.py` for a refit. Use an untouched copy to check the original file hashes. |
| A sentence looks misclassified | Try `--explain` and compare the input with the limitations on pages 12–13. This is a forced choice among six labels. |

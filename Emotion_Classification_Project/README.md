# Emotion Classification in Social Media Text Using Machine Learning

**King Faisal University · Computer Science, CCSIT · Machine Learning (CS-415)**  
Final submission supervised by Prof. Alaa Sagheer

| Student | ID | Responsibility |
|---|---|---|
| Ali Ahmed Albahrani | 223010869 | Data and preprocessing |
| Muhanad Alsalem | 223012114 | Evaluation and report |
| Moaml Aldhneen | 223045372 | Modeling |

This package reproduces the experiments behind *Emotion Classification in Social Media Text Using Machine Learning: A Comparative and Reproducible Study*. Both experiments classify English messages as sadness, joy, love, anger, fear or surprise. The interactive model can also answer **uncertain**. The labels describe patterns in language and cannot establish the writer's emotional state.

**Start here.** If you downloaded `Final_Submission.zip`, extract it, open `Final_Submission/02_Source_Code` and extract `Emotion_Classification_Project.zip` there. Open the extracted folder containing `requirements.txt`, `predict.py` and `everyday/`. You can run the two trained models immediately after [setting up Python](#1-set-up-python). No dataset is needed for the demo.

### Experiment 1 · Kaggle Emotions

**Linear SVM** achieved the highest mean training cross-validation macro-F1 (0.9428). It correctly classified 3,821 of 4,000 held-out messages. These results apply to the cleaned sample.

| Candidate | Mean CV macro-F1 | Fold SD | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 0.0861 | 0.0000 | 34.83% | 0.0861 |
| Logistic Regression | 0.9163 | 0.0054 | 93.05% | 0.9240 |
| Linear SVM | 0.9428 | 0.0041 | 95.53% | 0.9498 |
| Random Forest | 0.9096 | 0.0065 | 92.13% | 0.9199 |

The [full-precision results](results/model_comparison.csv) record accuracy as a fraction. The paper rounds percentage ties upward. The [quality assurance summary](results/qa_summary.md) records testing and repeat runs.

### Experiment 2 · Reddit and Kaggle

We kept the Experiment 1 model and compared it with two SVMs trained on both sources. Three-fold validation favored word and character features. For this table the models must choose a single emotion. Each source uses a fresh test set.

| Source | Original SVM | Mixed words | Mixed words and characters |
|---|---:|---:|---:|
| 622 emotional Reddit comments | 35.05% | 77.33% | **78.78%** |
| 4,000 new Kaggle messages | **95.00%** | 93.35% | 94.10% |

The interactive model answered 429 of 622 emotional comments and declined 1,481 of 1,584 neutral comments. Of all 532 labels it issued across the two groups, 374 were correct. For the selection process, group metrics, limitations and instructions to repeat all fits, see the [Experiment 2 guide](everyday/README.md) and [executed notebook](everyday/Walkthrough.ipynb).

## 1. Set up Python

Extract the ZIP. Open a terminal in `Emotion_Classification_Project`, the directory containing `run_experiment.py`. Keep the original archive for comparison. Use a trusted copy because loading a joblib model can execute Python code.

The reference run used 64-bit Python 3.12.14 on Linux x86-64, with two CPU equivalents and an 8 GiB memory limit. A GPU is unnecessary. Use Python 3.12 and the pinned [dependencies](requirements.txt). The exact versions and machine details are in [run metadata](results/run_metadata.json).

**Windows Git Bash (MINGW64)**

Open Git Bash in the project directory and confirm the file is visible before continuing.

```bash
ls requirements.txt
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python -m everyday --interactive --compare
```

Type a sentence and press Enter. Use `:quit` to leave the comparison. If the first line fails, run `find . -name requirements.txt` and change into the folder containing both `predict.py` and the main `requirements.txt`. The file in `everyday/` adds dependencies for retraining. If the Python launcher is unavailable, use `python -m venv .venv` with 64-bit Python 3.12.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The remaining commands work in any activated environment. If PowerShell blocks activation, replace `python` in each command with `.\.venv\Scripts\python.exe`, including the installation command.

## 2. Obtain the data

Follow the [download and checksum instructions](data/README.md) to place the original Kaggle Emotions v1 file at `data/text.csv`. The CSV is needed for training, primary verification and full replay. The offline check of Experiment 2 uses the supplied outputs. GoEmotions data and MiniLM assets are downloaded and verified automatically when required. See [Experiment 2 data and split rules](everyday/README.md#data-and-split-rules). The submitted pipelines, results and figures are included, so you can try predictions and run the test suite without the CSV.

## 3. Verify and reproduce the paper

Run all commands from the project directory. Start with a freshly extracted copy so both experiments can use the original SVM file. Preserve that copy for paper generation.

**Offline software and Experiment 2 checks** work without the CSV.

```bash
python -m pytest tests/ everyday/ -q
python -m everyday.verify
```

**Check both experiments with the source data.** The second command downloads pinned GoEmotions data on first use and checks the two deployed models against the recorded decisions.

```bash
python verify_results.py --strict-reference
python -m everyday.replay
```

**Retrain Experiment 2** on a fresh copy before running the primary training script. A CPU run needs several minutes and internet access for the first feature download. The results go to `everyday/rerun/`. See [the detailed instructions](everyday/README.md#reproduce-or-audit) for comparing the rerun with the release.

```bash
python -m pip install -r everyday/requirements.txt
python -m everyday.experiment --dataset data/text.csv
python -m everyday.verify --output everyday/rerun
python -m everyday.replay --output everyday/rerun
```

**Retrain Experiment 1** in a working copy. Run the commands in this order. Stop and inspect any failure before proceeding.

```bash
python verify_results.py --strict-reference
python run_experiment.py --dataset data/text.csv
python verify_results.py
python -m pytest tests/ everyday/ --ignore=tests/test_paper.py -q
```

1. **Check the submitted files first.** The strict check also compares original binary files, figure bytes, timing records and run metadata with the archived checksums. It needs a freshly extracted project and the original CSV.
2. **Train again.** One command cleans the data, creates the splits, compares all four models, saves fitted pipelines, runs the separate sensitivity study, and regenerates tables, figures and the reproduction record. It replaces generated files in `results/`, `figures/` and `saved_models/`.
3. **Verify the new run.** The verifier reconstructs the split, checks training-only vocabulary and IDF, predicts with the saved pipelines, independently counts errors and recalculates scores, and checks the CV winner and extension results. It compares full-precision results and deterministic file hashes with [the frozen paper manifest](report_generation/submission_manifest.json). Wall-clock times, metadata, serialized models and figure bytes can change on a new run. The normal check permits these byte differences.
4. **Run the tests.** The suite exercises normalization, row exclusions, stratification, fold isolation, scoring, repeatability, saved models, predictions and the command-line interface. Synthetic examples are confined to software tests. The four document tests require the original figure bytes. Run them in the offline check on a fresh copy, as regenerated chart files can differ across platforms.

Verification writes [a summary](results/verification_report.txt) and returns a nonzero status on failure. Both verification modes preserve the frozen reference. `report_generation/freeze.py` created that reference once and is outside the reproduction procedure. Preserve the manifest if any value differs.

**Optional direct paper check.** From the project root, run the following command with the path to the separate DOCX. It checks the cover title, 360 entries across 14 research tables and all four research figures. Run this before either full retraining workflow if you also need to compare archived file bytes. The example assumes you extracted the project into `02_Source_Code` and kept the paper in its sibling folder.

```bash
python verify_results.py --paper "../../01_Research_Paper/Final_Research_Paper.docx"
```

The direct comparison checks the published tables and charts. The ordinary verifier always compares against the numerical paper reference, even when the document itself is elsewhere.

## 4. Try predictions

For the model trained on both sources, use the following commands. The comparison displays both the original and updated answers. Only add `--force-six` when studying the forced-choice test.

```bash
python -m everyday --interactive --compare
python -m everyday --text "I love you" --compare
```

For the original Kaggle model alone, run

```bash
python predict.py --text "I am so happy that I passed my exam"
python predict.py --examples
python predict.py --interactive
```

Use `:quit` or end of input to leave interactive mode. Each message goes through the training cleaner and the selected fitted TF-IDF pipeline. The six examples illustrate usage and contribute no test scores. Linear SVM outputs a class label without a probability estimate.

## 5. Understand the experiment

- **Cleaning.** Of 416,809 rows, 44,650 belonged to 22,295 groups with conflicting labels. Removing all such rows and 632 extra copies left 371,527 unique normalized texts. This exclusion changes the population being evaluated. Every Kaggle source message already used only lowercase English letters and spaces, so the file cannot support an emoji or punctuation comparison.
- **Primary protocol.** `milestone_reproduction` uses seed 42 for two stratified `train_test_split` calls. The first takes the 20,000-row training return as the sample. The second retains 16,000 for training and 4,000 for testing. All models use the same shuffled five training folds. Each fold fits its own unigram and bigram TF-IDF vectorizer and classifier. The largest mean validation macro-F1 determines the winner before test evaluation. The fold SD uses a population divisor of five.
- **Sensitivity study.** Seeds 7, 83 and 137 draw three disjoint samples from the remaining rows in that order. Each uses a common 4,000-row holdout for balanced Linear SVM fits on nested training sizes of 4,000, 8,000 and 16,000 and an unweighted fit on 16,000. These comparisons leave the primary selection unchanged.
- **Historical comparison.** The earlier report gave Linear SVM 95.58% accuracy and 0.9502 macro-F1. All audit and class counts matched, but four of 36 confusion cells differed. Without the original row IDs, fitted pipelines and fold assignments, the cause is unresolved. [The comparison table](results/milestone_comparison.csv) gives each historical value, new value, absolute gap and rounding check. A historical discrepancy alone does not fail verification of the final paper.

## 6. Locate the evidence

| Location | Contents |
|---|---|
| [Configuration](config.yaml) and [source modules](src/) | Sampling, cleaning, TF-IDF, models, training, scoring, sensitivity analysis and plotting |
| [Reproduction record](results/reproducibility.md) and [metrics](results/metrics.json) | Summary, detailed scores and confusion matrices with actual classes in rows and predictions in columns |
| `results/data_profile.json`, `dataset_audit.csv`, `distribution.csv` | Source schema, missing values, exclusions and class counts |
| `results/split_manifest.csv` and `predictions.csv` | Ordered source IDs, normalized text hashes, validation fold numbers 1–5, test fold 0, true labels and predictions |
| `results/cross_validation.csv`, `class_metrics.csv`, `timings.csv` | Per-fold scores, class metrics and final fit and prediction times in seconds |
| [Extension results](results/extensions.csv) and [membership](results/extensions_manifest.csv) | Each training subset, common test rows and predictions by seed and variant |
| [Figures](figures/) and [saved models](saved_models/) | PNG and PDF figures and four fitted joblib pipelines |
| [Experiment 2](everyday/) and [its results](everyday/release/) | Cross-validation, thresholds, predictions, source-specific metrics, trained mixed model, notebook and replay tools |
| [Report resources](report_generation/) | Frozen inputs, milestone transcription, error analysis and document generator |

**Experiment 1 notebook.** Open [the walkthrough](notebooks/Emotion_Classification.ipynb) in VS Code with the Jupyter extension or in an existing Jupyter installation. Select the virtual environment as the Python kernel and run the cells in order after data setup. By default it reconstructs the sample, refits one validation fold and reads the submitted results. Set `FULL_RERUN = True` to launch the full command-line workflow from the notebook.

**Paper.** Use the original archive for paper generation because the generator checks the exact submitted PNG bytes. See [the paper input guide](report_generation/README.md). To regenerate the editable paper from verified reference values and figures, run `python report_generation/build_paper.py --output-dir paper`. Open the resulting DOCX in LibreOffice Writer or Microsoft Word and export it as PDF. The two submitted paper files are supplied separately. Page breaks can vary with local fonts and rendering software.

## Troubleshooting

| Symptom | Resolution |
|---|---|
| File not found for requirements.txt | Open the extracted folder containing `predict.py`. The full download contains a second ZIP under `02_Source_Code` that needs extraction. |
| Missing module or incompatible wheel | Check `python --version` and `python -m pip --version`. Recreate the environment with 64-bit Python 3.12 and install the pinned versions. |
| Missing CSV or checksum mismatch | Check for nested folders, duplicate file extensions or an edited CSV. Extract v1 again and verify the exact bytes. |
| Missing models or incomplete results | Extract a fresh copy or rerun the full experiment to completion, then run the normal verifier. |
| Strict verification fails after retraining | Check the untouched archive with `--strict-reference`. Use normal verification for regenerated files. |
| A deterministic result differs | Keep the failure report. Compare the CSV hash, ordered split, configuration and package versions against the frozen reference. CPU and numerical library differences may affect ties. Reproduce in the recorded environment before interpreting the difference. |

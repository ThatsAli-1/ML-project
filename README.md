# Emotion Classification in Social Media Text Using Machine Learning: A Comparative and Reproducible Study by Ali Ahmed Albahrani, Muhanad Alsalem and Moaml Aldhneen

King Faisal University · Computer Science · CS-415 · Final submission

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ThatsAli-1/ML-project/blob/main/Emotion_Classification_Project/notebooks/Emotion_Classification.ipynb) **[Open the completed notebook](https://colab.research.google.com/github/ThatsAli-1/ML-project/blob/main/Emotion_Classification_Project/notebooks/Emotion_Classification.ipynb)**

All 16 code cells have saved outputs. To rerun them, choose **Runtime → Run all** in Colab. No file upload, API key or GPU is needed. Section 8 lets you try a sentence.

**[Download the complete submission](https://github.com/ThatsAli-1/ML-project/raw/refs/heads/main/CS415_Emotion_Classification_Ali_Ahmed_Albahrani-Muhanad_Alsalem-Moaml_Aldhneen.zip)**

[Read the paper](Final_Submission/01_Research_Paper/Final_Research_Paper.pdf) · [Edit in Word](Final_Submission/01_Research_Paper/Final_Research_Paper.docx) · [Download the code and trained models](https://github.com/ThatsAli-1/ML-project/raw/refs/heads/main/Final_Submission/02_Source_Code/Source_Code_Ali_Ahmed_Albahrani-Muhanad_Alsalem-Moaml_Aldhneen.zip) · [Testing guide](Emotion_Classification_Project/README.md)

[Check all 11 course requirements by page](Emotion_Classification_Project/results/qa_summary.md#course-template-checklist). The 15-page paper includes the outcomes list on page 13, references and team roles on page 14, and the appendix and ethics disclosure on page 15. The source ZIP contains the same code as the project folder.

## One experiment with four classifiers

Which classifier best distinguishes sadness, joy, love, anger, fear and surprise in English social media posts? We used one stratified sample of 20,000 messages from Kaggle Emotions. The four candidates shared the same five training folds and the same 4,000 held-out messages. **Linear SVM** won on the 16,000 training examples by mean validation macro-F1, before we scored the test set.

| Candidate | Mean CV macro-F1 | Correct out of 4,000 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 0.0861 | 1,393 | 34.83% | 0.0861 |
| Logistic regression | 0.9163 | 3,722 | 93.05% | 0.9240 |
| **Linear SVM** | **0.9428** | **3,821** | **95.53%** | **0.9498** |
| Random forest | 0.9096 | 3,685 | 92.13% | 0.9199 |

**How far does 95.53% carry?** The score describes this cleaned Kaggle test set. A form of “feel” appears in 3,952 of the 4,000 messages. Only 48 lack one, and the selected classifier got 21 of those right. Page 13 of the paper examines these same predictions and explains why short messages can be difficult.

## Optional local setup for Windows

On Windows, extract both ZIPs to short paths to avoid the Windows path length limit. For example, extract the outer ZIP to `C:\ML` and the inner ZIP directly into `02_Source_Code`.

1. Extract `CS415_Emotion_Classification_Ali_Ahmed_Albahrani-Muhanad_Alsalem-Moaml_Aldhneen.zip`. Open `Final_Submission/02_Source_Code` and extract `Source_Code_Ali_Ahmed_Albahrani-Muhanad_Alsalem-Moaml_Aldhneen.zip`. For a Git clone, open the existing [project folder](Emotion_Classification_Project/).
2. Open **Git Bash** in the folder containing both `requirements.txt` and `predict.py`. Use 64-bit Python 3.12.
3. Run the commands below. The saved model and the offline checks work without a Kaggle download.

```bash
ls requirements.txt predict.py
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python verify_results.py --archive-only
python -m pytest tests/ -q
python predict.py --interactive --explain
```

Enter one English sentence per line. The terminal shows the selected model’s prediction and the vocabulary it recognizes. Type `:quit` to exit.

## Reproduce the paper

Use the [setup guide](Emotion_Classification_Project/README.md#1-set-up-python) for PowerShell, macOS and Linux. Follow the [dataset guide](Emotion_Classification_Project/data/README.md) to place the original Kaggle v1 file at `data/text.csv`. Use a working copy for training, which replaces the saved outputs.

```bash
python verify_results.py --strict-reference
python run_experiment.py --dataset data/text.csv
python verify_results.py
```

The [implementation guide](Emotion_Classification_Project/README.md#4-system-design) maps Géron’s project checklist to the code. The [executed notebook](Emotion_Classification_Project/notebooks/Emotion_Classification.ipynb) walks through the shared split, model selection and prediction errors. The [verification summary](Emotion_Classification_Project/results/qa_summary.md) records what was checked and how the scores compare with the course milestone.

## Check a ZIP download

Run `sha256sum CS415_Emotion_Classification_Ali_Ahmed_Albahrani-Muhanad_Alsalem-Moaml_Aldhneen.zip` in Git Bash from the download folder and compare the digest below. The second digest identifies the inner source ZIP.

```text
d90c5842c07d03622ffee13c4a3dcc12091c4eafe536969647ed17d300c16de7  CS415_Emotion_Classification_Ali_Ahmed_Albahrani-Muhanad_Alsalem-Moaml_Aldhneen.zip
5cddbadef0b05c14473353beb29fcfe887559f7d0e77a7adaeda7616692a4dc0  Source_Code_Ali_Ahmed_Albahrani-Muhanad_Alsalem-Moaml_Aldhneen.zip
```

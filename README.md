# Emotion Classification in Social Media Text Using Machine Learning: A Comparative and Reproducible Study

King Faisal University · Computer Science · CS-415 · Final submission

**[Download the complete submission](https://github.com/ThatsAli-1/ML-project/raw/refs/heads/main/Final_Submission.zip)**

[Read the PDF](Final_Submission/01_Research_Paper/Final_Research_Paper.pdf) · [Editable Word report](Final_Submission/01_Research_Paper/Final_Research_Paper.docx) · [Download only the source code and models](https://github.com/ThatsAli-1/ML-project/raw/refs/heads/main/Final_Submission/02_Source_Code/Emotion_Classification_Project.zip)

The 15-page report covers both experiments. Pages 7–10 compare the original classifiers and examine their errors. Pages 11–13 explain the new training data, feature comparison, fresh test sets and interactive behavior. Page 14 covers limitations and reproduction.

## What changed on fresh messages?

The original linear SVM classified 3,821 of 4,000 messages correctly on its first Kaggle test (95.53% accuracy, 0.9498 macro-F1). We kept that model fixed and compared it with two SVMs trained on Kaggle and Reddit data. The table shows six-way accuracy on **new** samples.

| Test set | Original SVM | Mixed words | Mixed words and characters |
|---|---:|---:|---:|
| 622 emotional Reddit comments | 35.05% | 77.33% | **78.78%** |
| 4,000 new Kaggle messages | **95.00%** | 93.35% | 94.10% |

The selected word and character SVM made 272 more correct Reddit predictions and 36 fewer correct Kaggle predictions than the original model. The interactive version can display **uncertain**. It answered 429 of 622 emotional comments and withheld a label for 1,481 of 1,584 neutral comments. Across both groups, 374 of 532 issued labels were correct.

## Try both models in Git Bash on Windows

1. Extract `Final_Submission.zip`. The PDF and Word versions are in `01_Research_Paper`.
2. Open `02_Source_Code` and extract `Emotion_Classification_Project.zip`. If you cloned the repository, use the existing [project directory](Emotion_Classification_Project/) instead.
3. Open Git Bash in the folder containing **both** `requirements.txt` and `predict.py`. Use 64-bit Python 3.12 and run the commands below.

```bash
ls requirements.txt predict.py
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python -m everyday --interactive --compare
```

Enter one English sentence per line. Type `:quit` to exit. **Paper SVM** is the original model and **Everyday** is the updated model. Neither needs a dataset download for predictions. The guide includes [PowerShell, Linux and macOS setup](Emotion_Classification_Project/README.md#1-set-up-python).

## Verify and reproduce

With the same environment active, run the offline checks from the project directory.

```bash
python -m pytest tests/ everyday/ -q
python -m everyday.verify
```

For full verification, follow the [Kaggle v1 setup](Emotion_Classification_Project/data/README.md). Preserve the trained models in a fresh copy. The replay command downloads the pinned GoEmotions files on first use.

```bash
python verify_results.py --strict-reference
python -m everyday.replay
```

- [Step-by-step guide for both experiments](Emotion_Classification_Project/README.md) includes retraining commands and a check of the actual Word tables and figures.
- [Experiment 1 notebook](Emotion_Classification_Project/notebooks/Emotion_Classification.ipynb) covers the benchmark and sampling checks.
- [Experiment 2 notebook](Emotion_Classification_Project/everyday/Walkthrough.ipynb) and [methods](Emotion_Classification_Project/everyday/README.md) cover all five feature configurations, the decision rule and both test sources.
- [Verification summary](Emotion_Classification_Project/results/qa_summary.md) includes the submitted paper checksums and limitations.

## Check the download

To check a download in Git Bash, run `sha256sum Final_Submission.zip` in its folder. Compare the result with the first entry below.

```text
f8d81569141982bfd9f06f7bc5cbc7d6239157decf4a7bca2b2287a3d59945f4  Final_Submission.zip
ee409148da9994e56f333b4758f978bf86b23c6a4c8c5c92e4577d49b5111877  Emotion_Classification_Project.zip
```

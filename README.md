# ML-project

## Emotion Classification in Twitter Text Using Machine Learning

King Faisal University · CS-415 · Final submission

[Download the original course ZIP](https://github.com/ThatsAli-1/ML-project/raw/refs/heads/main/Final_Submission/02_Source_Code/Emotion_Classification_Project.zip) · [Research paper (PDF)](Final_Submission/01_Research_Paper/Final_Research_Paper.pdf) · [Editable paper (Word)](Final_Submission/01_Research_Paper/Final_Research_Paper.docx)

The [submission folder](Final_Submission/) contains the paper in both formats and the original ZIP with 91 files. The same [project files](Emotion_Classification_Project/) are available to browse or run directly after cloning this repository.

The study compares four classifiers on a stratified sample of 20,000 messages across six emotion labels. Linear SVM achieved the highest mean training cross-validation macro-F1 (0.9428). It correctly classified 3,821 of 4,000 held-out messages, with a test macro-F1 of 0.9498.

### Try the updated comment model

[Download the updated repository](https://github.com/ThatsAli-1/ML-project/archive/refs/heads/main.zip) · [Experiment and results](Emotion_Classification_Project/everyday/README.md) · [Executed notebook](Emotion_Classification_Project/everyday/Walkthrough.ipynb)

On a new set of 622 single-emotion Reddit comments, six-way accuracy increased from 35.05% to 78.78%. On a separate 4,000-message Kaggle sample, it decreased from 95.00% to 94.10%. The interactive version can say **uncertain** and declined 193 of the 622 emotional comments. The results page reports coverage and neutral-message errors separately.

This follow-up is included in the repository. The course ZIP and research paper above retain their original experiment. From the updated repository root with Python 3.12 activated, run

```bash
cd Emotion_Classification_Project
python -m pip install -r requirements.txt
python -m everyday --interactive --compare
```

Enter one sentence per line. Type `:quit` to finish. No corpus or additional model download is needed for this comparison.

### Reproduce the original course experiment

Use a Python 3.12 virtual environment. From the repository root or the folder where you extracted the project ZIP, run

```bash
cd Emotion_Classification_Project
python -m pip install -r requirements.txt
python predict.py --text "I am so happy that I passed my exam"
```

Prediction and the software tests work without the raw dataset. To reproduce the experiments, follow the [Kaggle download and checksum instructions](Emotion_Classification_Project/data/README.md). From the project directory, verify the original files before retraining.

```bash
python verify_results.py --strict-reference
python run_experiment.py --dataset data/text.csv
python verify_results.py
python -m pytest tests/ -q
```

See the [full instructions](Emotion_Classification_Project/README.md), [executed notebook](Emotion_Classification_Project/notebooks/Emotion_Classification.ipynb) and [verification summary](Emotion_Classification_Project/results/qa_summary.md).

The SHA-256 checksum of the original project ZIP is `8046248c3d6ea8c3482cca92f5811eb17beb9f09a85d7fb5aff2d9a1113f7029`.

# Experiment 2 · Emotion classification in everyday social media comments

The second model in *Emotion Classification in Social Media Text Using Machine Learning* helps with short English comments. It predicts sadness, joy, love, anger, fear or surprise. If an auxiliary neutral score wins or two labels tie, it responds **uncertain**. The result describes patterns in text and cannot establish what a person feels.

## Try it in Git Bash

Both the project ZIP and the [GitHub repository](https://github.com/ThatsAli-1/ML-project) include this experiment. If you downloaded the full submission, extract the project ZIP inside `02_Source_Code` first. Open the folder containing both `predict.py` and the `everyday` directory. With the original Python 3.12 environment activated, run

```bash
python -m everyday --interactive --compare
```

Type one sentence per line. Use `:quit` to exit. Omit `--compare` to see only the new answer. The selected model works offline with the original dependencies. On a fresh machine, follow the [Python setup guide](../README.md#1-set-up-python) and run `python -m pip install -r requirements.txt` first. For Git Bash, activate the environment with `source .venv/Scripts/activate`.

| Illustrative input | Paper SVM | Everyday |
| --- | --- | --- |
| I love you | sadness | love |
| wow | sadness | surprise |
| The library opens at noon. | sadness | uncertain |
| The front door creaked in the middle of the night. | fear | uncertain |

These are demonstrations. The phrase “I love you” occurs in the additional training corpus and is a weak test of generalization. The last example also illustrates a cost of abstaining. It can miss an implied emotion the original model picked up.

### Useful commands

```bash
python -m everyday --text "I love you" --compare
python -m everyday --examples
python -m everyday.verify
python -m pytest tests/ everyday/ -q
```

The [executed walkthrough](Walkthrough.ipynb) shows the comparison, threshold choice and error counts. Only load joblib files from a trusted copy. Run `python predict.py --interactive` for the unchanged Experiment 1 model.

## Held-out comparison

![Six-way accuracy for the original model, a mixed-data word model and the selected model on two fresh sources](comparison.png)

For a direct comparison, each model must choose one of the six emotions for every single-emotion example. Neutral examples are evaluated separately below. Use `--force-six` only to study this forced-choice behavior.

| Independent test partition | Original SVM | Mixed data, words only | Mixed data, words and characters |
| --- | ---: | ---: | ---: |
| GoEmotions, 622 comments | 218 correct · 35.05% | 481 · 77.33% | 490 · 78.78% |
| Kaggle, 4,000 new messages | 3,800 correct · 95.00% | 3,734 · 93.35% | 3,764 · 94.10% |
| GoEmotions macro-F1 | 0.3301 | 0.7597 | 0.7738 |
| Kaggle macro-F1 | 0.9469 | 0.9152 | 0.9288 |

The updated model made 272 more correct choices on the new Reddit sample and 36 fewer on the new Kaggle sample. The words-only comparison already shows most of the Reddit gain. It changes the training source mix, neutral class, input processing and vocabulary settings together. Adding characters to that comparison contributes nine more correct Reddit classifications.

Among 597 emotional Reddit comments without a form of “feel”, the original model got 203 right and the updated model got 472 right. In the 54 comparable Kaggle messages both got 27 right. For the 49 emotional Reddit comments of three words or fewer, the counts were 17 and 35. These subgroups are descriptive. Neither corpus represents all conversations.

### What the interactive mode actually returns

The system scores the six emotions and an auxiliary neutral class. It issues a label only when the top emotion beats every other score by more than a selected margin. On the 2,172 development comments, we tested margins from 0 to 1 in 0.05 steps and required at least 50% coverage of emotional examples. We maximized six-label micro-F1, calculated as twice the number of correct emotion answers divided by the sum of all answers and all emotional messages. The best margin was **0.00**. Consequently a narrow win can still yield a wrong answer. Raw margins are not probabilities.

- **Emotional comments.** The interactive model answered 429 of 622 (68.97%). Of those answers, 374 were correct and 55 were wrong. It withheld 193 answers.
- **Neutral comments.** The model withheld a label on 1,481 of 1,584 (93.50%). The remaining 103 neutral comments received an emotion.
- **Across both groups.** Of 532 emotion labels actually shown, 374 were correct (70.30% precision). Of the 622 emotional comments, 374 received a correct label (60.13% recall). This distinction matters when deciding how to use the demo.

## Why the paper uses two test sets for Kaggle

Experiment 1 uses a fixed 20,000-message Twitter sample. An exploratory audit found that 3,952 of its 4,000 test messages contained *feel*, *feels*, *feeling*, *feelings* or *felt*. The original SVM got 3,800 of those correct and 21 of the other 48 correct. The latter group is small and the grouping was chosen after looking at errors. Adding the word “feel” to a prompt is no guarantee of a correct prediction.

This follow-up asks whether a model trained on both sources can recognize the six emotions in shorter comments while retaining performance on the original type of text. It also measures how often the system declines to label neutral comments. The 95.53% result is specific to the original test set. Sections 7.5, 7.6 and 8 of the revised paper report the follow-up separately. No interactive demonstration contributes to the benchmark score.

## How the study follows the book

We adapted Aurélien Géron's [ML project checklist](https://github.com/ageron/handson-mlp/blob/710bb45c445bb6789e0267faf4e5b27bbe2b4f49/ml-project-checklist.md) from *Hands-On Machine Learning with Scikit-Learn and PyTorch*.

| Reference | Application here |
| --- | --- |
| [Chapter 2, end-to-end project](https://github.com/ageron/handson-mlp/blob/710bb45c445bb6789e0267faf4e5b27bbe2b4f49/02_end_to_end_machine_learning_project.ipynb) | Reserve fresh tests, fit learned vocabulary inside folds, compare five feature configurations, then persist the selected model. |
| [Chapter 3, classification](https://github.com/ageron/handson-mlp/blob/710bb45c445bb6789e0267faf4e5b27bbe2b4f49/03_classification.ipynb) | Report per-class scores, confusion matrices and errors by subgroup. Choose an abstention threshold on development data. |
| [Chapter 15, transformer encoders](https://github.com/ageron/handson-mlp/blob/710bb45c445bb6789e0267faf4e5b27bbe2b4f49/15_transformers_for_nlp_and_chatbots.ipynb) | Test a frozen encoder as an additional representation. We used MiniLM through ONNX Runtime on CPU and trained only the linear classifier. |

The datasets, feature weights, threshold rule and evaluation criteria below are project decisions. The book supplies the workflow.

### Data and split rules

- **Kaggle.** Retain the original 16,000 training records. Exclude all 80,000 records from the original sample and the three earlier sensitivity samples when drawing a fresh, class-stratified 4,000-message test with seed 415. The original rules for removing contradictory labels and duplicates still apply.
- **GoEmotions.** Use the [official Google Research data](https://github.com/google-research/google-research/tree/7951440944924ac61b6e2f9a2a3c715834005c40/goemotions/data) and its predefined training, development and test partitions. See [Demszky et al. (2020)](https://aclanthology.org/2020.acl-main.372/). Retain only single labels whose names match the six target emotions or neutral. Do not remap the other 21 labels. This defines a narrower, easier task than unrestricted Reddit classification.
- **Overlap.** Remove masked names, links and mentions. Keep punctuation and contractions for the new classifier. Use the paper's normalized text as a deduplication key. Remove empty keys and any GoEmotions key present in the cleaned Kaggle corpus. Remove conflicting training groups, then keep one row per key with precedence for training, then development, then test. Check disjointness at runtime. Paraphrases, shared authors and pretrained model exposure remain possible.
- **Privacy.** The repository includes model weights, vocabulary, aggregate scores and per-example decisions with text digests. Raw datasets and the local feature cache are excluded. Digests support reproducibility and cannot guarantee anonymity. Inference does not transmit typed messages to a server.

### Development and model selection

The fit contains 16,000 Kaggle messages and 17,844 GoEmotions comments, including 12,696 neutral training examples. Three shuffled folds stratify jointly by source and label, with seed 42. The balanced one-vs-rest linear SVM uses C = 1, L2 regularization and squared hinge loss. Each fold fits its own TF-IDF vocabulary and inverse document frequencies. The input blocks are individually L2-normalized.

- Word features include unigrams and bigrams with minimum document frequency 2 and a cap of 40,000.
- Character features use word-boundary 3–5-grams with minimum document frequency 3 and a cap of 50,000. Their block weight is 0.6 when present.
- Optional [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) features use a frozen 384-dimensional sentence encoder. The pinned CPU model accepts one sequence at a time, truncated to 128 tokens. We mean-pool unpadded hidden states and normalize them. Only the training experiment uses these downloads for the published feature comparison.

For selection, the best of the six emotion scores is evaluated on every non-neutral validation row. We average the two sources' macro-F1 scores with equal weight, then average across folds. The larger source therefore cannot dominate selection through sample count alone.

| Features | GoEmotions macro-F1 | Kaggle macro-F1 | Mean | Fold SD |
| --- | ---: | ---: | ---: | ---: |
| Words | 0.75894 | 0.90790 | 0.83342 | 0.01072 |
| Words + characters | 0.77680 | 0.91679 | 0.84680 | 0.00928 |
| Words + MiniLM × 0.5 | 0.78563 | 0.89269 | 0.83916 | 0.01028 |
| Words + MiniLM × 1 | 0.78120 | 0.88865 | 0.83493 | 0.00992 |
| Words + characters + MiniLM | 0.78984 | 0.90364 | 0.84674 | 0.00887 |

The two leading configurations were effectively tied. The transformer combination had the highest GoEmotions validation score. The word and character combination led on the joint criterion and needs no encoder download for interactive use. Fold SD is the sample standard deviation of the three joint scores. See [fold-level measurements](release/folds.csv).

## Reproduce or audit

Run from `Emotion_Classification_Project` in a trusted copy. Keep the original paper SVM and split manifests. The application reads the released model by default, and training writes to a separate folder.

1. **Verify offline.** Run `python -m everyday.verify` to check file digests, fold selection, threshold choice, prediction counts, confusion matrices, group metrics and abstentions. This does not refit a model.
2. **Replay each decision.** Put the [Kaggle v1 CSV](../data/README.md) in `data/text.csv`. Run `python -m everyday.replay`. It obtains the pinned GoEmotions files, reconstructs the partitions and checks both deployed models one message at a time. Text digests join the predictions with the original records. The training control is scored in the saved table and refitted in step 3.
3. **Repeat all 15 candidate fits and the final fits.** Install the experiment dependencies and run the commands below. First use needs internet access for Google Research data and the MiniLM comparison. Expect several minutes on CPU. Downloaded assets and vectors go to `everyday/.cache/`. A clean cache triggers fresh feature extraction.

```bash
python -m pip install -r everyday/requirements.txt
python -m everyday.experiment --dataset data/text.csv
python -m everyday.verify --output everyday/rerun
python -m everyday.replay --output everyday/rerun
python -m everyday.plot --output everyday/rerun --save everyday/rerun/comparison.png
python -m everyday --model-dir everyday/rerun --interactive
```

Use [selection.json](release/selection.json) for the recorded software versions, source checksums and model selection. [Development thresholds](release/thresholds.csv), [per-row decisions](release/predictions.csv) and [full metrics](release/metrics.json) support independent review. Class codes 0–5 follow the original order and 6 represents neutral. The `everyday` column records the best of six even if the `answered` flag is false. False means the interface withheld the label. The [verifier](verify.py) checks each run against its own files. Compare rerun metrics with the released metrics separately. Minor numerical differences between CPU libraries may affect the very close feature ranking.

This is an exploratory follow-up. In further development, track coverage and errors on independently labeled, consented messages. Keep a new test partition for any change informed by these results. Never count an abstention as a correct emotion prediction.

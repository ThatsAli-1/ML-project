# Obtaining the Emotions CSV

The study uses Nidula Elgiriyewithana’s [Emotions dataset on Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/emotions), version 1, [DOI 10.34740/KAGGLE/DSV/7563141](https://doi.org/10.34740/KAGGLE/DSV/7563141). Kaggle lists the license as “Other (specified in description)” and the description gives no explicit permission to redistribute the CSV. The source archive therefore omits the dataset.

## Download and placement

1. Open the Kaggle link. Select version 1 under the dataset versions if necessary. Choose **Download** and sign in to Kaggle if prompted.
2. Extract `text.csv` from the ZIP into this `data` directory. From the directory containing `run_experiment.py`, its path must be `data/text.csv`.
3. Leave the exported index, row order, encoding and line endings intact. Avoid resaving the file in a spreadsheet editor.

Alternatively, from the project root, download the public archive and extract it with Python. On Windows PowerShell use `curl.exe` in place of `curl`.

```bash
curl -fL https://www.kaggle.com/api/v1/datasets/download/nelgiriyewithana/emotions -o emotions.zip
python -m zipfile -e emotions.zip data
```

The unversioned endpoint can change if the author publishes a new version. Use the manual steps above to retrieve v1 if Kaggle requests a sign-in, the ZIP cannot be read or the hash differs.

## Verify the extracted file

Run this command in the project root in the activated Python 3.12 environment.

```bash
python -c "from pathlib import Path; from src.data_loader import sha256; p=Path('data/text.csv'); print(p.stat().st_size, sha256(p))"
```

The reference ZIP was 16,440,679 bytes. The extracted CSV has **44,916,111 bytes** and **416,809 data records**. Its SHA-256 digest is

```text
5f2254945d620f7013d8b516c1bde76791af54cc6c94984404c136886285b430
```

Both the main experiment and verification check the extracted file. The exported index is excluded from the model. `source_id` records the zero-based position of the data row, excluding the header. Only `text` supplies features. The `label` codes are 0 sadness, 1 joy, 2 love, 3 anger, 4 fear and 5 surprise.

Return to the [execution instructions](../README.md#3-verify-and-reproduce-the-paper).

## Reddit data in Experiment 2

The second study uses the official [GoEmotions partitions](https://github.com/google-research/google-research/tree/7951440944924ac61b6e2f9a2a3c715834005c40/goemotions/data) in addition to Kaggle v1. Running `python -m everyday.replay` in the project folder downloads the pinned label list and three TSV files into `everyday/.cache/godata/`. It checks each SHA-256 against [the recorded values](../everyday/release/selection.json). Only the full feature comparison downloads MiniLM. See [the Experiment 2 instructions](../everyday/README.md#reproduce-or-audit).

# Reproduction record

Run started 2026-12-14T16:43:04+00:00.
Dataset SHA-256 `5f2254945d620f7013d8b516c1bde76791af54cc6c94984404c136886285b430`

Split SHA-256 `36f44516ee2fb7546da2837ed0eed5f572fb81adee86f1e873518c31006f7edc`

The ordered manifest encodes the test partition as fold 0.
No normalized text occurs on both sides of the split.
Training CV selected **Linear SVM** before the held-out scores were computed.

| Candidate | CV mean | Fold SD | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 0.0861 | 0.0000 | 34.83% | 0.0861 |
| Logistic Regression | 0.9163 | 0.0054 | 93.05% | 0.9240 |
| Linear SVM | 0.9428 | 0.0041 | 95.53% | 0.9498 |
| Random Forest | 0.9096 | 0.0065 | 92.13% | 0.9199 |

## Historical comparison

- audit matches at published precision 7/7
- distribution matches at published precision 24/24
- model matches at published precision 6/24
- class matches at published precision 18/24
- matrix matches at published precision 32/36

See milestone_comparison.csv for every difference. The previous split IDs, fold assignments and implementation were unavailable. Matching class totals cannot establish that the same records were sampled.

The extension samples exclude all primary records. See extensions.csv for separate comparisons and run_metadata.json for settings and versions.

Run `python verify_results.py` against the frozen submission to check this run.

**Attribution failure detector on held-out papers (45 citations); 5-fold grouped CV over 130 citations**

| Model                    |   Threshold |   Precision |   Recall |    F1 |   PR-AUC | CV PR-AUC     | CV F1         |
|:-------------------------|------------:|------------:|---------:|------:|---------:|:--------------|:--------------|
| NLI threshold (baseline) |        0.5  |       0.722 |    0.722 | 0.722 |    0.763 | 0.729 ± 0.155 | 0.641 ± 0.110 |
| NLI baseline (tuned τ)   |        0    |       0.471 |    0.889 | 0.615 |    0.763 | 0.729 ± 0.155 | 0.589 ± 0.105 |
| LogisticRegression       |        0.37 |       0.514 |    1     | 0.679 |    0.688 | 0.709 ± 0.188 | 0.622 ± 0.192 |
| RandomForest             |        0.46 |       0.5   |    1     | 0.667 |    0.721 | 0.664 ± 0.205 | 0.601 ± 0.202 |
| GradientBoosting         |        0.16 |       0.462 |    1     | 0.632 |    0.662 | 0.629 ± 0.186 | 0.484 ± 0.269 |

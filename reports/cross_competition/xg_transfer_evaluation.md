# Cross-competition xG transfer check

Exploratory transfer of frozen four-feature models to the other competition's held-out final test.
No target test data were used for fitting, calibration, tuning, or selection.
Whole-match bootstrap 95% intervals use 1,000 draws (seed 42).
Runtime scikit-learn version: 1.9.1; both frozen models reproduced their saved native-test predictions within 1e-12 before transfer.

| Source model | Target held-out test | Variant | Shots / matches | ROC-AUC | Brier | Log-Loss |
|---|---|---|---:|---:|---:|---:|
| Premier League 2015/16 | Mondial 2022 test (13 matches) | Transferred model | 311 / 13 | 0.8242 [0.7630, 0.8813] | 0.0881 [0.0659, 0.1146] | 0.3006 [0.2385, 0.3730] |
| Premier League 2015/16 | Mondial 2022 test (13 matches) | Source train-rate constant | 311 / 13 | 0.5000 [0.5000, 0.5000] | 0.1157 [0.0836, 0.1506] | 0.3963 [0.3075, 0.4930] |
| Premier League 2015/16 | Mondial 2022 test (13 matches) | StatsBomb provider xG | 311 / 13 | 0.8338 [0.7681, 0.8968] | 0.0777 [0.0570, 0.1014] | 0.2777 [0.2112, 0.3525] |
| Mondial 2022 | Premier League 2015/16 test (76 matches) | Transferred model | 2053 / 76 | 0.7707 [0.7386, 0.7970] | 0.0870 [0.0778, 0.0966] | 0.3003 [0.2753, 0.3277] |
| Mondial 2022 | Premier League 2015/16 test (76 matches) | Source train-rate constant | 2053 / 76 | 0.5000 [0.5000, 0.5000] | 0.0972 [0.0869, 0.1074] | 0.3447 [0.3170, 0.3720] |
| Mondial 2022 | Premier League 2015/16 test (76 matches) | StatsBomb provider xG | 2053 / 76 | 0.7937 [0.7632, 0.8208] | 0.0793 [0.0698, 0.0890] | 0.2794 [0.2517, 0.3086] |

## Reading this result

The transferred model is evaluated without adapting it to the target competition. The source-train prevalence is a simple probability baseline. StatsBomb xG is provided only as a same-shot provider reference; it is not an independent benchmark because its training data are unknown.

These two seasons provide an initial transfer check, not proof that xG generalizes to all leagues, seasons, or providers. Do not use the target-test scores to select or tune the model.
Understat was not used in this report.

# AI4I Machine Failure Classification

A reproducible baseline study of machine-failure classification for predictive maintenance using the AI4I 2020 dataset.

## Project overview

This project compares three binary classifiers using five sensor measurements:

- Logistic Regression
- Decision Tree
- Random Forest

The dataset is synthetic. Its `Machine failure` target is imbalanced, so model comparison includes precision, recall, F1-score, and confusion matrices rather than relying on accuracy alone.

## Dataset

The project uses the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

- Records: 10,000
- Original columns: 14
- Normal operation records: 9,661
- Machine failure records: 339
- Selected features: air temperature, process temperature, rotational speed, torque, and tool wear
- Target: `Machine failure` (0 = no failure, 1 = failure)

Source: [UCI Machine Learning Repository — AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance)

DOI: 10.24432/C5HS5C

## Requirements and setup

The checked-in dependency versions were used for the reproducibility run described below. That run used Python 3.14.0.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

## Run the analysis

Run from the repository root:

```bash
python -m src.main
```

The command reads `data/raw/ai4i2020.csv` relative to the project files, prints validation and test metrics, and saves both plots under `reports/figures/`. It creates the output directory if needed. To choose paths explicitly:

```bash
python -m src.main --data-path data/raw/ai4i2020.csv --output-dir reports/figures --no-show
```

Use `--show-plots` to open the generated charts interactively. Default paths are rooted at the project. Explicit absolute paths are used as-is; explicit relative `--data-path` and `--output-dir` values are resolved from the repository root, independent of the shell's current directory.

To invoke the script directly from another working directory, use its absolute path:

```bash
python /path/to/ai4i-machine-failure-classification/src/main.py \
  --data-path data/raw/ai4i2020.csv \
  --output-dir reports/figures --no-show
```

## Tests and lint

Install the development dependencies with the setup command above, then run the same checks as CI from the repository root:

```bash
python -m ruff check src tests
python -m unittest discover -s tests -v
python -m compileall -q src tests
python -m pip check
```

The tests cover the command-line entry point, running from outside the repository root with relative repository-root paths, creation of a nested output directory, stratified split sizes, and preservation of the originally reported test metrics.

## Data preparation and evaluation protocol

The data is split with stratification into 60% training, 20% validation, and 20% test data using `random_state=42`. The Logistic Regression scaler is fitted only on the training partition and then applied to validation and test data. Decision Tree and Random Forest use the original, unscaled features.

Model settings are kept as in the original experiment:

- Logistic Regression: `max_iter=1000`, `class_weight="balanced"`
- Decision Tree: `class_weight="balanced"`, `random_state=42`
- Random Forest: `n_estimators=100`, `class_weight="balanced"`, `random_state=42`, `n_jobs=-1`

Threshold checks for Logistic Regression (0.50, 0.40, and 0.30) are reported on the validation set only. Decision Tree and Random Forest validation results use 0.50. The final test report uses the unchanged 0.50 threshold for all three models. Test metrics are calculated for reporting; the script does not select a model or threshold from test results.

## Previously reported results

The original reported test results and confusion matrices are retained unchanged. Running the refactored pipeline in the checked environment (Python 3.14.0 and the pinned dependencies) reproduced the values below.

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
|:---|---:|---:|---:|---:|
| Logistic Regression | 82.95 | 14.36 | 80.88 | 24.39 |
| Decision Tree | 97.15 | 57.97 | 58.82 | 58.39 |
| Random Forest | 97.55 | 63.01 | 67.65 | 65.25 |

Confusion matrices use the order `[[TN, FP], [FN, TP]]`:

Logistic Regression:

```text
[[1604, 328], [13, 55]]
```

Decision Tree:

```text
[[1903, 29], [28, 40]]
```

Random Forest:

```text
[[1905, 27], [22, 46]]
```

![Model performance comparison](reports/figures/model_metrics_comparison.png)

The project history states that the test set was inspected during development. These values should therefore be treated as exploratory results, not as a final independent estimate on a previously untouched test set. The reproducibility run confirms the existing outputs; it does not remove that limitation.

## Generated figures

The analysis writes these files to the selected output directory:

- `machine_failure_distribution.png`
- `model_metrics_comparison.png`

## Limitations

- AI4I 2020 is synthetic and is not a direct measurement from a particular industrial facility.
- The failure class is a small minority of the dataset; false alarms and missed failures have different operational costs.
- The recorded test-set results are exploratory because the test set was inspected during development.
- A real deployment would require validation with representative industrial data and an agreed operating-cost threshold.

## Project structure

```text
ai4i-machine-failure-classification/
├── .github/
│   └── workflows/
│       └── ci.yml
├── .gitignore
├── README.md
├── pyproject.toml
├── requirements-dev.txt
├── requirements.txt
├── data/
│   └── raw/
│       └── ai4i2020.csv
├── reports/
│   └── figures/
│       ├── machine_failure_distribution.png
│       └── model_metrics_comparison.png
├── src/
│   ├── __init__.py
│   ├── data_analysis.py
│   └── main.py
└── tests/
    ├── test_cli.py
    └── test_data_analysis.py
```

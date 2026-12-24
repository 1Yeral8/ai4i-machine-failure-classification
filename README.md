# AI4I Machine Failure Classification

A Machine Learning Project for Predictive Maintenance

## 1. Project Overview

This project aims to predict machine failures using sensor measurements and machine learning classification algorithms.

The objective is to develop models that can identify potential machine failures based on operational data and compare their predictive performance.

Three machine learning algorithms are implemented and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

The project focuses on binary classification and the challenges of imbalanced datasets in predictive maintenance.

## 2. Dataset

This project uses the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

**Dataset Information:**
- Total records: 10,000
- Total original attributes: 14
- Normal operation records: 9,661
- Machine failure records: 339

The dataset is synthetic and designed to simulate predictive maintenance scenarios in industrial environments.

**Dataset Source:**  
[UCI Machine Learning Repository - AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance)

**DOI:** 10.24432/C5HS5C

### Selected Features

Five sensor features were selected for model training:

- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

### Target Variable

The target variable is `Machine failure`.

- 0: No machine failure
- 1: Machine failure

## 3. Data Preprocessing

The following preprocessing steps were performed:

- Selected five sensor features.
- Separated input features (X) and target variable (y).
- Split the dataset into training, validation, and test sets.
- Used stratified sampling to preserve class proportions.
- Applied StandardScaler to Logistic Regression features.
- Used class weighting to address class imbalance.

### Dataset Splitting

The dataset was divided into three subsets:

| Dataset | Percentage |
|---|---:|
| Training | 60% |
| Validation | 20% |
| Test | 20% |

StandardScaler was fitted only on the training data and then applied to validation and test data to prevent data leakage during scaling.

Decision Tree and Random Forest models were trained using the original, unscaled features.

## 4. Machine Learning Models

### 4.1 Logistic Regression

- Maximum iterations: 1000
- Class weighting: balanced
- Feature scaling: StandardScaler

### 4.2 Decision Tree

- Class weighting: balanced
- Random state: 42
- Feature scaling: Not required

### 4.3 Random Forest

- Number of trees: 100
- Class weighting: balanced
- Random state: 42
- Parallel processing: enabled

## 5. Decision Threshold Selection

Different decision thresholds were investigated using the validation dataset.

The evaluated thresholds were:

- 0.50
- 0.40
- 0.30

The final threshold was set to 0.50 for all three models in the reported test comparison.

Threshold selection is important because lowering the threshold can increase failure detection (Recall), but it can also increase false alarms.

## 6. Model Evaluation

The models were evaluated using the following classification metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

These metrics provide different perspectives on model performance, particularly because the dataset contains significantly more normal operating records than failure records.

## 7. Results

All three models were evaluated on the test dataset using a decision threshold of 0.50.

### Model Performance Comparison

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
|:---|---:|---:|---:|---:|
| Logistic Regression | 82.95 | 14.36 | 80.88 | 24.39 |
| Decision Tree | 97.15 | 57.97 | 58.82 | 58.39 |
| Random Forest | 97.55 | 63.01 | 67.65 | 65.25 |

### Confusion Matrices

**Logistic Regression**

```text
[[1604  328]
 [  13   55]]
```

**Decision Tree**

```text
[[1903   29]
 [  28   40]]
```

**Random Forest**

```text
[[1905   27]
 [  22   46]]
```

### Model Performance Visualization

![Model Performance Comparison](reports/figures/model_metrics_comparision.png)

## 8. Key Findings

The experimental results show that:

- Random Forest achieved the highest Accuracy (97.55%).
- Random Forest achieved the highest Precision (63.01%).
- Random Forest achieved the highest F1-Score (65.25%).
- Logistic Regression achieved the highest Recall (80.88%).
- Decision Tree provided a different balance between false alarms and missed failures.

Random Forest provided the best overall balance between Precision and Recall among the evaluated models.

However, Logistic Regression detected a larger proportion of actual machine failures.

This demonstrates that model selection depends not only on overall accuracy but also on the operational cost of false alarms and missed failures.

## 9. Limitations

- The dataset is synthetic and does not represent direct measurements from a specific industrial facility.
- The results may differ when models are applied to real industrial sensor data.
- The dataset has a significant class imbalance.
- The appropriate decision threshold depends on the operational costs of false alarms and missed failures.
- The test dataset was inspected during development. Therefore, the reported results should be considered exploratory rather than a final evaluation on a completely untouched independent test dataset.

## 10. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- PyCharm
- Git and GitHub

### Python Dependencies

The required libraries can be installed using:

```bash
pip install pandas numpy matplotlib scikit-learn
```

## 11. Project Structure

```text
ai4i-machine-failure-classification/
│
├── data/
│   └── raw/
│       └── ai4i2020.csv
│
├── reports/
│   └── figures/
│       └── model_metrics_comparison.png
│
├── src/
│   └── data.analysis.py
│
└── README.md
```

## 12. Conclusion

This project explored machine failure classification using three supervised machine learning algorithms.

The experiments demonstrated the importance of model evaluation, decision threshold selection, and handling class imbalance in predictive maintenance problems.

Random Forest achieved the highest F1-Score, while Logistic Regression achieved the highest Recall.

The project provides a practical foundation for further exploration of machine learning applications in industrial predictive maintenance.

---

**Project Status:** Initial Version Completed
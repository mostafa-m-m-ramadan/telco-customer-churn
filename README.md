# Telco Customer Churn: trees from scratch vs logistic regression

Predicting which telecom customers leave, and the trade-off that shows up when you stop looking at accuracy.

## The data

IBM Telco Customer Churn sample (also on Kaggle: `blastchar/telco-customer-churn`).
7,043 customers, 21 columns: 19 predictors, one ID column, and the target `Churn`.
16 predictors are categorical, 3 are numeric (tenure, MonthlyCharges, TotalCharges).

## Cleaning

- `TotalCharges` arrives as text with 11 blank cells. All 11 belong to customers with `tenure = 0`, who have never been billed, so they are filled with 0 instead of the median, which would invent a bill that never happened.
- 22 fully duplicated rows removed (checked after dropping `customerID`), leaving 7,021 rows.
- IQR rule (1.5 x IQR): zero outliers in all three numeric columns, so nothing removed.
- `customerID` dropped. Contract is treated as ordinal, the rest nominal.
- Class balance: 5,164 stay against 1,857 churn, so the majority class is 73.6%. The minority class is randomly oversampled on the training split only, never on the test split.

## Models

- **Decision tree, Gini and Entropy, written from scratch.** Impurity, information gain, recursive splitting and continuous-attribute threshold splits are implemented in Python, no scikit-learn. Depth 6. The root split comes out as `Contract` in both variants.
- **Logistic regression** on the standardised one-hot features.
- **Baseline** that predicts "No" for everyone.

Evaluation: confusion matrix, accuracy, precision, recall, F1, a cost matrix that prices a missed churner at 5x a false alarm, and 5-fold cross-validation.

## Results

Test set, 1,404 customers, 26.9% of them churners:

| Model | Accuracy | Precision | Recall | F1 | Cost |
|---|---|---|---|---|---|
| Tree (Gini) | 0.714 | 0.481 | 0.796 | 0.600 | 710 |
| Tree (Entropy) | 0.713 | 0.480 | 0.804 | 0.601 | 699 |
| Logistic regression | 0.749 | 0.520 | 0.841 | 0.643 | 593 |
| Always "No" | 0.731 | 0.000 | 0.000 | 0.000 | 1,890 |

5-fold cross-validation accuracy: tree (Gini) 0.725 +/- 0.007, tree (Entropy) 0.731 +/- 0.009, logistic regression 0.747 +/- 0.011.

## The trade-off

The tree trained without oversampling scores the highest accuracy in the whole project, 0.777, and it is the worst model where it matters. It catches 53% of the churners, so 176 of the 378 customers who leave are missed. Accuracy rewards it because 74% of the rows are "stayed".

Logistic regression gives up about 3 points of accuracy (0.749) and catches 84% of churners at F1 0.643. Under the cost matrix it lands at 593, against 1,017 for the unbalanced tree.

That is the point of the project: on an imbalanced problem the metric has to match the cost of the mistake. Accuracy alone picks the model that ignores the customers you are trying to keep.

Churn rate by contract, for context: month-to-month 42.6%, one year 11.3%, two year 2.8%.

## Files

- `run_pipeline.py` the pipeline in order: Play Tennis sanity check of the lab functions, preprocessing, class balance, EDA and PCA, the two trees, logistic regression, metrics, 5-fold CV, learning curves. Writes `outputs/results.json` and the figures.
- `dm_lib.py` the helper library: impurity measures, the from-scratch tree, the evaluation toolkit, oversampling. Adapted from the course lab material, and it carries that attribution in its header.
- `make_report.py` builds the written report from `outputs/results.json`.
- `data/Telco-Customer-Churn.csv` the dataset.
- `outputs/` results.json, run log, and the figures.

## Run it

```
pip install pandas numpy matplotlib scikit-learn
python run_pipeline.py
```

About 40 seconds on a laptop. `python make_report.py` regenerates the report afterwards.

---

*Written for CS475 Data Mining at MSA University, Fall 2026.*

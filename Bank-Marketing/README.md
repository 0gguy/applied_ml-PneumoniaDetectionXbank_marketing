# Bank Marketing Prediction Using Logistic Regression

## Approach

The goal of this problem set is to predict whether a bank customer subscribes to a term deposit after a direct-marketing phone campaign (`yes` or `no`). The required algorithm is Logistic Regression, implemented with scikit-learn. No other classifier is used.

Two models are compared throughout:

- Model A includes the call `duration` feature. It is a retrospective reference, because the call length is only known after the call has ended.
- Model B excludes `duration`. It represents realistic pre-contact prediction and is the practically relevant model.

The work follows these steps:

1. Explore the data and split it into training, validation and test sets.
2. Train a baseline Logistic Regression for Model A and Model B.
3. Test regularization strength and class weighting.
4. Tune the decision threshold on the validation set.
5. Evaluate the final configurations once on the test set, and interpret the coefficients.

All code is in `bank_marketing.ipynb`.

## Methodology

### Dataset

The data is the `bank-full.csv` file of the Bank Marketing dataset (Moro, Cortez and Rita, 2014), provided with the assignment and stored in `bank-data/`. The file uses a semicolon separator. It has 45,211 records and 17 columns: 16 input features and one target (`y`).

| Type | Features |
|---|---|
| Numerical | `age`, `balance`, `day`, `duration`, `campaign`, `pdays`, `previous` |
| Binary | `default`, `housing`, `loan` |
| Categorical | `job`, `marital`, `education`, `contact`, `month`, `poutcome` |
| Target | `y` (`yes` or `no`) |

The target is imbalanced: 39,922 `no` (88.30%) and 5,289 `yes` (11.70%). There are no null values and no duplicate rows. Four columns contain the value `unknown`: `poutcome` (36,959), `contact` (13,020), `education` (1,857) and `job` (288). It was kept as its own category.

### Exploratory data analysis

The feature analysis used the training split only.

- Students (28.7%) and retired customers (22.7%) have the highest subscription rates. Blue-collar customers have one of the lowest (7.1%).
- Customers with a housing loan subscribe less often (7.8%) than those without one (16.7%).
- Most `poutcome` values are `unknown`. Every row with `pdays = -1` (not previously contacted) has `poutcome = unknown`, so `unknown` mostly means no earlier contact. Customers with a previous outcome of `success` subscribed at 63.8%.
- `duration` has the highest correlation with the target (about 0.40). All other numerical correlations are below 0.11. The median call length was 431 seconds for `yes` and 163 seconds for `no`.

### Data preprocessing

The data was split 60% / 20% / 20% into training, validation and test sets. The split is stratified on `y` and uses `random_state=42`. No row appears in more than one split.

| Split | Rows | `no` | `yes` |
|---|---:|---:|---:|
| Training | 27,126 | 23,953 | 3,173 |
| Validation | 9,042 | 7,984 | 1,058 |
| Test | 9,043 | 7,985 | 1,058 |

Feature engineering and encoding:

- `previously_contacted` is 1 if `pdays` is not -1, and 0 otherwise. The value `pdays = -1` is then replaced with 0.
- `default`, `housing` and `loan` are encoded as 0 (`no`) and 1 (`yes`).
- The target is encoded as `no` = 0 and `yes` = 1, so `yes` is the positive class.
- Numerical features are scaled with `StandardScaler`.
- Categorical features are one-hot encoded with the first category dropped.

Preprocessing is part of the scikit-learn pipeline, so the scaler and encoder are fitted on training data only. Model A has 43 features after preprocessing and Model B has 42.

### Logistic Regression experiments

All models use `LogisticRegression(max_iter=1000, random_state=42)`. All fits converged.

1. Baseline: `C=1`, no class weighting, threshold 0.5.
2. Regularization and class weighting: `C` in {0.01, 0.1, 1, 10, 100} with `class_weight` set to `None` or `"balanced"`, for each model. A smaller `C` means stronger regularization.
3. Configuration selection: the highest validation F1 for `yes`. Ties are broken by Macro F1, then by precision for `yes`.
4. Threshold tuning: thresholds from 0.10 to 0.90 in steps of 0.01 were checked on the validation probabilities. The threshold with the highest F1 for `yes` was chosen, with ties broken by higher precision.
5. Final evaluation: the selected models were fitted on the training set only and evaluated once on the test set with the validation-selected thresholds.

The test set was not used to choose `C`, the class weight or the threshold.

## Findings

### Baseline (validation, threshold 0.5)

| Metric | Model A | Model B |
|---|---:|---:|
| Accuracy | 0.9023 | 0.8943 |
| Precision (yes) | 0.6571 | 0.6723 |
| Recall (yes) | 0.3459 | 0.1881 |
| F1 (yes) | 0.4533 | 0.2939 |
| Macro F1 | 0.6998 | 0.6184 |
| Balanced accuracy | 0.6610 | 0.5880 |
| ROC AUC | 0.9101 | 0.7692 |

Model A is better on almost every metric, mainly in recall. Accuracy is misleading here, because always predicting `no` would already give about 88.3%.

### Regularization and class weighting (validation F1 for yes, threshold 0.5)

| C | A, no weighting | A, balanced | B, no weighting | B, balanced |
|---:|---:|---:|---:|---:|
| 0.01 | 0.3864 | 0.5461 | 0.1941 | 0.3705 |
| 0.1 | 0.4461 | 0.5503 | 0.2799 | 0.3728 |
| 1 | 0.4533 | 0.5503 | 0.2939 | 0.3737 |
| 10 | 0.4558 | 0.5503 | 0.2952 | 0.3741 |
| 100 | 0.4556 | 0.5499 | 0.2952 | 0.3744 |

Balanced class weights gave the best configuration for both models: `C=1` for Model A and `C=100` for Model B. For `C` of 1 or more, the F1 differences are below 0.001, so the exact value of `C` matters very little. Only `C=0.01` was clearly worse.

Balanced weights raised recall a lot but lowered precision and increased false positives. For Model B at threshold 0.5, recall rose from 0.1881 to 0.6295, precision fell from 0.6723 to 0.2664 and false positives rose from 97 to 1,834. ROC AUC hardly changed (0.7692 to 0.7697), so class weighting mainly moved the decision boundary and did not improve the ranking of customers.

### Threshold tuning (validation)

| Model | Threshold | Precision (yes) | Recall (yes) | F1 (yes) | Macro F1 |
|---|---:|---:|---:|---:|---:|
| A | 0.63 | 0.4875 | 0.7363 | 0.5866 | 0.7577 |
| B | 0.65 | 0.4632 | 0.4405 | 0.4516 | 0.6904 |

Raising the threshold after class weighting increased precision and reduced false positives, at the cost of some recall. For Model B, false positives fell from 1,834 to 540, and recall fell from 0.6295 to 0.4405.

Compared with its own baseline, Model B improved in F1 for `yes` (0.2939 to 0.4516), recall (0.1881 to 0.4405) and Macro F1 (0.6184 to 0.6904). The cost was more false positives (97 to 540) and lower precision (0.6723 to 0.4632). The thresholds maximize F1 only. No business cost function was defined, so they are not necessarily the best choice in practice.

### Final test results

The test set was used once, with the configurations and thresholds fixed from validation.

| Metric | Model A (C=1, balanced, threshold 0.63) | Model B (C=100, balanced, threshold 0.65) |
|---|---:|---:|
| Accuracy | 0.8779 | 0.8747 |
| Precision (yes) | 0.4854 | 0.4625 |
| Recall (yes) | 0.7212 | 0.4376 |
| F1 (yes) | 0.5802 | 0.4497 |
| F1 (no) | 0.9286 | 0.9293 |
| Macro F1 | 0.7544 | 0.6895 |
| Weighted F1 | 0.8878 | 0.8732 |
| Balanced accuracy | 0.8099 | 0.6851 |
| ROC AUC | 0.9079 | 0.7711 |
| Confusion matrix (TN, FP, FN, TP) | 7176, 809, 295, 763 | 7447, 538, 595, 463 |

Test results are very close to the validation results for the same models (F1 for `yes`: 0.5866 to 0.5802 for Model A and 0.4516 to 0.4497 for Model B), so selecting on validation data did not cause noticeable overfitting.

Model A performs better, but it cannot be used before a call because it needs `duration`. Model B is the realistic model. It found 463 of the 1,058 subscribers and missed 595. Of the 1,001 customers it predicted as `yes`, 538 were wrong.

The test predictions and metrics are saved in the `results/` folder.

### Model interpretation

Odds ratios were calculated as `exp(coefficient)` from the final models. Numerical features are standardized, so their odds ratio refers to a one standard deviation increase. Categorical effects are relative to the dropped reference category (`job` = admin., `marital` = divorced, `education` = primary, `contact` = cellular, `month` = apr, `poutcome` = failure). The full coefficient tables are in `results/`.

| Feature | Model A odds ratio | Model B odds ratio |
|---|---:|---:|
| `poutcome` = success | 11.48 | 10.12 |
| `month` = mar | 4.96 | 3.06 |
| `duration` (per 1 SD) | 4.61 | not used |
| `month` = jan | 0.21 | 0.28 |
| `contact` = unknown | 0.22 | 0.32 |
| `housing` = yes | 0.46 | 0.63 |
| `loan` = yes | 0.60 | 0.73 |
| `campaign` (per 1 SD) | 0.75 | 0.79 |

A previous campaign success has the strongest positive association. March, October, September and December are positive and January, July, August, November and May are negative, compared with April. These month effects may reflect campaign timing and not customer behaviour. Having a housing loan or a personal loan, an unknown contact type and more calls in the current campaign are all linked to lower odds.

The coefficients show associations only, not causes. `poutcome` = unknown and `previously_contacted` carry almost the same information, so their coefficients should not be read separately.

### Limitations

- The classes are imbalanced (about 11.7% `yes`), so the default threshold misses most subscribers.
- Precision for `yes` is below 0.5 for both final models, so more than half of the predicted subscribers do not subscribe.
- Model B has a limited ROC AUC of about 0.77, so the pre-contact features carry only moderate signal.
- `C`, the class weight and the threshold were selected on one validation set, without cross-validation.
- There is no business cost function, so the thresholds are not proven optimal for real banking use.
- The data is observational, so no feature can be said to cause a subscription.

### Conclusion

Logistic Regression with balanced class weights and a tuned threshold detects many more subscribers than the baseline. For realistic pre-contact prediction (Model B), it reaches a test F1 of 0.4497 for `yes`, but with many false positives.

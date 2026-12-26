# Fraud Detection Machine Learning Project
## Summary
This program trains classifier models for the Synthetic Financial Datasets For Fraud Detection (PaySim) dataset: https://www.kaggle.com/datasets/ealaxi/paysim1.

I compared a Scikit-learn Random Forest and a PyTorch neural network on PaySim, a synthetic mobile-money transaction dataset. 

On the held-out test set, the Random Forest achieved higher average precision (0.488 vs. 0.281) and caught 153 more frauds while flagging 38 more legitimate transactions. At thresholds chosen to maximize validation F1, both models missed more than half of the 822 frauds.

## Test results

| Metric | Random Forest | Neural network |
| --- | --- | --- |
| Average precision | 0.4878 | 0.2812 |
| ROC AUC | 0.9606 | 0.9489 |
| Threshold | 0.205806 | 0.573833 |
| Fraud precision | 62.75% | 53.78% |
| Fraud recall | 42.82% | 24.21% |
| Fraud F1 | 0.5090 | 0.3339 |
| False positive rate | 0.0329% | 0.0269% |
| Transactions flagged | 561 | 370 |
| Frauds caught | 352 | 199 |
| Frauds missed | 470 | 623 |
| Legitimate transactions flagged | 209 | 171 |
| Legitimate transactions correctly cleared | 635,231 | 635,269 |

Both models achieved ROC AUC above 0.94, but the Random Forest caught 42.8% of frauds and the neural network caught 24.2%, 18.6 percentage points lower. With fraud accounting for just 0.129% of test transactions, average precision and the number of false alarms help show how useful each model’s alerts were, as opposed to using accuracy.


## Methodology
### Details

Both models used the same stratified 80/10/10 split with the seed 42. Preprocessing was done on the training set and used seven features derived from transaction time, type, and amount. 

The models are selected based on highest validation average precision, and the decision threshold was selected by maximizing validation F1 scores. The models were then evaluated on the held-out test set based on these fixed thresholds

### Standardization and Selected hyperparameters

The transaction step, which is an hourly time step and amount of money per transaction were standardized using sklearn's `StandardScaler`. The five transaction types were one-hot encoded using sklearn's `OneHotEncoder`. This results in seven different features.

Account IDs, the simulator's existing fraud flag, and the four balance fields were excluded due to causing data leakage. Account IDs were not included due the risk of the models remembering the individual accounts. The simulator's fraud flag was removed so the models can be evaluated independently to the simulator's classifier. The balance fields were excluded as PaySim cancels detected fraudulent transactions, so the balance fields can reveal information about the outcome.

| Setting | Random Forest | Neural network |
| --- | --- | --- |
| Trees | 50 | — |
| Maximum depth | 20 | — |
| Minimum samples per leaf | 1 | — |
| Feature fraction per split | 0.5 | — |
| Class weight | None | — |
| Hidden layer widths | — | (32, 32, 32) |
| Activation | — | Leaky ReLU |
| Learning rate | — | 0.003 |
| Batch size | — | 256 |
| Positive class weight | — | 10 |
| Selected epoch | — | 5 |

### Limitations

Due to a lack of chronological split, the models may be optimistic on the validation and test sets. The two models were not trained on past data with the intent of predicting future data. The random split mixes earlier and later transactions, so these results may overestimate performance on future transactions.

I intend on including a chronological split in the future.

## Validation results

The validation split contained 636,262 transactions, including 821 frauds (0.129%). The forest caught 162 more frauds and flagged nine more legitimate transactions. Both models missed more than half the frauds.

| Metric | Random Forest | Neural network |
| --- | --- | --- |
| Average precision | 0.4949 | 0.2808 |
| ROC AUC | 0.9637 | 0.9567 |
| Threshold | 0.205806 | 0.573833 |
| Fraud precision | 66.06% | 53.16% |
| Fraud recall | 44.34% | 24.60% |
| Fraud F1 | 0.5306 | 0.3364 |
| False positive rate | 0.0294% | 0.0280% |
| Transactions flagged | 551 | 380 |
| Frauds caught | 364 | 202 |
| Frauds missed | 457 | 619 |
| Legitimate transactions flagged | 187 | 178 |
| Legitimate transactions correctly cleared | 635,254 | 635,263 |

## Reproduction

I used Python 3.13.1. Download [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1), extract the CSV, and save it as `data/paysim_data.csv` in the repository root.

With a virtual environment activated, run these commands from the repository root. Run the remaining commands from `src/` so the scripts can find the dataset and models.

```bash
python -m pip install -r requirements.txt
cd src
```

### Reproduce the results with saved models

The comparison script loads `models/random_forest.joblib` and `models/tuned_classifier.pt` from the repository root. It selects each threshold on the validation set and prints the hyperparameters and results as Markdown tables.

```bash
python compare_models.py         # Validation only
python compare_models.py --test  # Validation and held-out test
```

### Retrain the models (optional)

These commands run the full hyperparameter searches and overwrite the saved models. The forest search fits 288 candidates. The neural network search trains 324 configurations for five epochs each.

```bash
python random_forest.py
python neural_network.py
```

The forest bundle includes its fitted preprocessor. The neural network saves its preprocessor separately as `models/tuned_preprocessor.joblib` for inference on new transactions.

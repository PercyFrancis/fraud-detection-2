import matplotlib.pyplot as plt
from preprocessing import prepare_data
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, average_precision_score,
    precision_recall_curve, roc_auc_score, auc, ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
)
from pathlib import Path
import joblib

from sklearn.model_selection import ParameterGrid
param_grid = {
    "max_depth": [1, 3, 5, 8, 12, 20], # this will take very long
    "min_samples_leaf": [1, 3, 5, 10],
    "n_estimators":  [10, 20, 50],
    "max_features": ["sqrt", 0.5],
    "class_weight": [None, "balanced"]
}

best_ap = float("-inf")
best_model = None
results = []


# param_grid = {
#     "n_estimators":  [10, 20],
#     "max_depth": [8, 12, 20],
#     "class_weight": [None, "balanced"]
# }

X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = prepare_data(return_preprocessor=True)

for params in ParameterGrid(param_grid):
    random_forest = RandomForestClassifier(
        **params,
        random_state=42,
        n_jobs=-1
    )

    print(random_forest)

    random_forest.fit(X_train, y_train)
    probabilities = random_forest.predict_proba(X_val)[:, 1]
    predictions = random_forest.predict(X_val)

    print(probabilities)
    print(predictions)
    print("Average precision:", average_precision_score(y_val, probabilities))
    print("Accuracy:", accuracy_score(y_val, predictions))
    print("Precision:", precision_score(y_val, predictions))
    print("Recall:", recall_score(y_val, predictions))
    print("F1-score:", f1_score(y_val, predictions))
    print(classification_report(
        y_val, predictions, zero_division=0
    ))

    cm = confusion_matrix(y_val, predictions)

    print(cm)

    # ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["not fraud", "fraud"]).plot(cmap="Blues")
    # PrecisionRecallDisplay.from_estimator(random_forest, X_val, y_val)
    # plt.show()


    # find the best model
    ap = average_precision_score(y_val, probabilities)
    f1 = f1_score(y_val, predictions)
    if ap > best_ap:
        best_ap = ap
        best_model = random_forest

    results.append({**params, "average_precision": ap, "f1_score": f1})
    print(params, ap)

results_df = pd.DataFrame(results)
print(results_df.sort_values("average_precision", ascending=False))

# save the best model and the preprocessor
model_path = Path("../models/random_forest.joblib")
model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump({
    "model": best_model,
    "preprocessor": preprocessor,
    "validation_ap": best_ap,
}, model_path)

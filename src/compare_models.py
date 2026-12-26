import argparse
import joblib
import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    confusion_matrix, precision_recall_curve,
)

from neural_network import TunableFraudClassifier
from preprocessing import prepare_data

def score_models(X):
    with torch.inference_mode():
        features = torch.as_tensor(X, dtype=torch.float32)
        nn_scores = network(features).sigmoid().squeeze(-1).numpy()

    return {
        "Random Forest": forest.predict_proba(X)[:, fraud_col],
        "Neural network": nn_scores,
    }


def best_f1_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[np.argmax(f1)])


def metrics(labels, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(
        labels, scores >= threshold, labels=[0, 1]
    ).ravel()
    return {
        "Average precision": f"{average_precision_score(labels, scores):.4f}",
        "ROC AUC": f"{roc_auc_score(labels, scores):.4f}",
        "Threshold": f"{threshold:.6f}",
        "Fraud precision": f"{tp / (tp + fp):.2%}",
        "Fraud recall": f"{tp / (tp + fn):.2%}",
        "Fraud F1": f"{2 * tp / (2 * tp + fp + fn):.4f}",
        "False positive rate": f"{fp / (fp + tn):.4%}",
        "Transactions flagged": f"{tp + fp:,}",
        "Frauds caught": f"{tp:,}",
        "Frauds missed": f"{fn:,}",
        "Legitimate transactions flagged": f"{fp:,}",
        "Legitimate transactions correctly cleared": f"{tn:,}",
    }

def print_table(title, rows, column="Metric"):
    print(f"## {title}\n")
    print(f"| {column} | Random Forest | Neural network |")
    print("| --- | --- | --- |")
    for label, left, right in rows:
        print(f"| {label} | {left} | {right} |")
    print()

def report(title, model_scores, labels):
    results = {
        name: metrics(labels, scores, thresholds[name])
        for name, scores in model_scores.items()
    }
    forest_metrics = results["Random Forest"]
    print_table(title, [
        (metric, value, results["Neural network"][metric])
        for metric, value in forest_metrics.items()
    ])

_, X_val, X_test, _, y_val, y_test, _ = prepare_data()

saved_forest = joblib.load("../models/random_forest.joblib")
forest = saved_forest["model"]
fraud_col = list(forest.classes_).index(1)

checkpoint = torch.load(
    "../models/tuned_classifier.pt", map_location="cpu", weights_only=True
)
params = checkpoint["params"]
network = TunableFraudClassifier(
    input_size=checkpoint["input_size"],
    hidden_sizes=params["hidden_sizes"],
    is_leaky=params["leaky"],
)
network.load_state_dict(checkpoint["model_state_dict"])
network.eval()


parser = argparse.ArgumentParser()
parser.add_argument("--test", action="store_true", help="Evaluate the held-out test set")
args = parser.parse_args()

print_table("Selected hyperparameters", [
    ("Trees", forest.n_estimators, "—"),
    ("Maximum depth", forest.max_depth, "—"),
    ("Minimum samples per leaf", forest.min_samples_leaf, "—"),
    ("Feature fraction per split", forest.max_features, "—"),
    ("Class weight", forest.class_weight, "—"),
    ("Hidden layer widths", "—", params["hidden_sizes"]),
    ("Activation", "—", "Leaky ReLU" if params["leaky"] else "ReLU"),
    ("Learning rate", "—", params["lr"]),
    ("Batch size", "—", params["batch_size"]),
    ("Positive class weight", "—", params["pos_weight"]),
    ("Selected epoch", "—", checkpoint["epoch"]),
], column="Setting")

thresholds = {}
validation_scores = score_models(X_val)
for name, scores in validation_scores.items():
    thresholds[name] = best_f1_threshold(y_val, scores)

report("Validation results", validation_scores, y_val)
if args.test:
    report("Test results", score_models(X_test), y_test)

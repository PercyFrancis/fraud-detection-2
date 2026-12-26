import torch
import numpy as np
from preprocessing import prepare_data
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    average_precision_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    PrecisionRecallDisplay, ConfusionMatrixDisplay,
)
from copy import deepcopy
from sklearn.model_selection import ParameterGrid
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import precision_recall_curve
from time import perf_counter
from tqdm import tqdm


class FraudClassifier(nn.Module):
    def __init__(self, input_size=7):
        super().__init__()
        self.layer1 = nn.Linear(input_size, 32)
        self.layer2 = nn.Linear(32, 64)
        self.layer3 = nn.Linear(64, 16)
        self.output = nn.Linear(16, 1)

        self.relu = nn.ReLU()
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.leaky_relu(self.layer2(x))
        x = self.relu(self.layer3(x))
        return self.output(x)
    
# for testing
class SmallFraudClassifier(nn.Module):
    def __init__(self, input_size=7):
        super().__init__()
        self.layer1 = nn.Linear(input_size, 8)
        self.output = nn.Linear(8, 1)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        return self.output(x)

# Tunable version for checking hyperparameters
# all layers are ReLU except for layer 1, similar to FraudClassifer.
class TunableFraudClassifier(nn.Module):
    def __init__(self, input_size, hidden_sizes, is_leaky=False):
        super().__init__()
        layers = []
        in_features = input_size

        for index, width in enumerate(hidden_sizes):
            layers.append(nn.Linear(in_features, width))

            if is_leaky: # leaky layers
                layers.append(nn.LeakyReLU(negative_slope=0.01))
            else:
                layers.append(nn.ReLU())

            in_features = width

        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = torch.zeros((), device=device)
    total_samples = 0

    for features, labels in tqdm(
        loader, desc="Training", unit="batch", mininterval=0.5, leave=False
    ):
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        batch_size = features.size(0)
        total_loss += loss.detach() * batch_size
        total_samples += batch_size

    return (total_loss / total_samples).item()

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    scores = []
    targets = []

    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)

            logits = model(features)
            loss = criterion(logits, labels)
            probabilities = logits.sigmoid()

            batch_size = features.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            scores.append(probabilities.squeeze(-1).cpu().numpy())
            targets.append(labels.squeeze(-1).cpu().numpy())

    return (
        total_loss / total_samples,
        np.concatenate(targets),
        np.concatenate(scores),
    )

if __name__ == "__main__":

    # load dataset
    X_train, X_val, X_test, y_train, y_val, y_test, pipeline = prepare_data()
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.to_numpy(), dtype=torch.float32).reshape(-1, 1)
    train_data = TensorDataset(X_train_tensor, y_train_tensor)

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val.to_numpy(), dtype=torch.float32).reshape(-1, 1)
    val_data = TensorDataset(X_val_tensor, y_val_tensor)
    
    # setup
    grid = {
        "hidden_sizes": [(32,), (32, 32), (32, 32, 32), (16,), (64, 32), (32, 64, 16)],
        "lr": [0.001, 0.0001, 0.003],
        "batch_size": [256, 1024, 4096],
        "leaky": [True, False],
        "pos_weight": [1, 10, 100],
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_ap = float("-inf")
    val_loader = DataLoader(
        val_data,
        batch_size=4096,
        shuffle=False
    )

    results = []

    for params in ParameterGrid(grid):

        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([params["pos_weight"]], dtype=torch.float32, device=device)
        )
        # set up model
        torch.manual_seed(1144)
        model = TunableFraudClassifier(
            input_size=X_train.shape[1],
            hidden_sizes=params["hidden_sizes"],
            is_leaky=params["leaky"]
        ).to(device)

        print(model)

        optimizer = optim.Adam(model.parameters(), lr=params["lr"])

        # dataloader
        train_loader = DataLoader(
            train_data,
            batch_size=params["batch_size"],
            shuffle=True,
            generator=torch.Generator().manual_seed(1144),
        )

        # train the neural network
        num_epochs = 5
        # train_losses = []
        # val_losses = []
        for epoch in range(1, num_epochs + 1):
            start = perf_counter()
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

            train_seconds = perf_counter() - start

            start = perf_counter()
            val_loss, val_labels, val_scores = evaluate(model, val_loader, criterion, device)
            ap = average_precision_score(val_labels, val_scores)
            val_seconds = perf_counter() - start

            throughput = len(train_loader.dataset) / train_seconds
            print(
                f"Epoch {epoch}/{num_epochs} | "
                f"Train {train_seconds:.1f}s ({throughput:,.0f} transactions/s) | "
                f"Validation + AP {val_seconds:.1f}s | AP {ap:.4f}",
                flush=True,
            )

            results.append({
                **params,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "average_precision": ap,
            })

            print(params, epoch, train_loss, val_loss, ap)

            if ap > best_ap:
                best_ap = ap
                best_params = params.copy()
                best_epoch = epoch
                best_state = deepcopy(model.state_dict())    

            # extra details
            # val_predictions = (val_scores >= 0.5).astype(int)
            # print("Average precision:", )
            # print("Precision:", precision_score(val_labels, val_predictions))
            # print("Recall:", recall_score(val_labels, val_predictions))
            # print(classification_report(
            #     val_labels, val_predictions, zero_division=0
            # ))
            
    print("Best validation AP:", best_ap, best_params, "epoch:", best_epoch)
    
    # import matplotlib.pyplot as plt
    # # plt.yscale('log')
    # plt.plot(train_losses)
    # plt.plot(val_losses)
    # plt.show()

    # obtain best threshold based on f1 scores

    model = TunableFraudClassifier(
        input_size=X_train.shape[1],
        hidden_sizes=best_params["hidden_sizes"],
        is_leaky=best_params["leaky"],
    ).to(device)
    model.load_state_dict(best_state)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [best_params["pos_weight"]], dtype=torch.float32, device=device
        )
    )

    _, labels, scores = evaluate(model, val_loader, criterion, device)
    precision, recall, thresholds = precision_recall_curve(labels, scores)

    # The last precision/recall pair has no corresponding threshold.
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)

    i = np.argmax(f1)
    threshold = float(thresholds[i])

    print(f"Threshold: {threshold:.6f}")
    print(f"Precision: {p[i]:.3f}  Recall: {r[i]:.3f}  F1: {f1[i]:.3f}")

    # save the model
    model_dir = Path("../models")
    model_dir.mkdir(exist_ok=True)

    torch.save({
        "model_state_dict": best_state,
        "input_size": X_train.shape[1],
        "params": best_params,
        "epoch": best_epoch,
        "validation_ap": best_ap,
        "threshold": threshold,
    }, model_dir / "tuned_classifier.pt")

    joblib.dump(pipeline, model_dir / "tuned_preprocessor.joblib")


    rankings = pd.DataFrame(results).sort_values(
        "average_precision", ascending=False, kind="stable"
    ).reset_index(drop=True)

    best_per_config = rankings.drop_duplicates(subset=list(grid))

    print(best_per_config.to_string(index=False))
    rankings.to_csv(model_dir / "neural_network_rankings.csv", index=False)
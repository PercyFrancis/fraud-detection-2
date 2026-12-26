import pandas as pd
import torch
from neural_network import TunableFraudClassifier
import joblib

# load the model

checkpoint = torch.load(
    "../models/tuned_classifier.pt",
    map_location="cpu",
    weights_only=True,
)

model = TunableFraudClassifier(
    input_size=checkpoint["input_size"],
    hidden_sizes=checkpoint["params"]["hidden_sizes"],
    is_leaky=checkpoint["params"]["leaky"],
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

pipeline = joblib.load("../models/tuned_preprocessor.joblib")
threshold = checkpoint["threshold"]


# Inference example

transaction = pd.DataFrame([{
    "step": 250,
    "type": "TRANSFER",
    "amount": 450000.0
}])

# transform

processed = pipeline.transform(transaction)

features = torch.tensor(
    processed,
    dtype=torch.float32
)

# inference


with torch.inference_mode():
    logit = model(features)
    probability = torch.sigmoid(logit).item()

prediction = int(probability >= threshold)

print("Fraud score:", probability)
print("Prediction:", prediction)
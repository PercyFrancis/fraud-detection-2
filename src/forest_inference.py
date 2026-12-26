import pandas as pd
import joblib

# load the model

saved = joblib.load("../models/random_forest.joblib")
model = saved["model"]

# inference example

transaction = pd.DataFrame([{
    "step": 250,
    "type": "TRANSFER",
    "amount": 450_000.0,
}])

features = saved["preprocessor"].transform(transaction)
fraud_column = list(model.classes_).index(1)

fraud_score = model.predict_proba(features)[0, fraud_column]
prediction = model.predict(features)[0]

print("Fraud score:", fraud_score)
print("Prediction:", prediction)
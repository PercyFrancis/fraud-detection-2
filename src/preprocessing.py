import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

def prepare_data(return_preprocessor=True):
    df = pd.read_csv("../data/paysim_data.csv")

    X = df[["step", "type", "amount"]]
    y = df["isFraud"]

# Train temp split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

# validation test split
    X_test, X_val, y_test, y_val = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        stratify=y_temp,
        random_state=42
    )

    pipeline = ColumnTransformer([
    ("step", StandardScaler(), ["step"]),
    ("type", OneHotEncoder(sparse_output=False), ["type"]),
    ("amount", StandardScaler(), ["amount"])
])

    X_train_processed = pipeline.fit_transform(X_train)
    X_val_processed = pipeline.transform(X_val)
    X_test_processed = pipeline.transform(X_test)

    # print(X_train_processed.shape)
    # print(pipeline.get_feature_names_out())
    if (return_preprocessor):
        return (
            X_train_processed,
            X_val_processed,
            X_test_processed,
            y_train,
            y_val,
            y_test,
            pipeline
        )
    return (
        X_train_processed,
        X_val_processed,
        X_test_processed,
        y_train,
        y_val,
        y_test
    )
    
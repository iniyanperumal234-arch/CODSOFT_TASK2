import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
TRAIN_DEFAULT = ROOT / "data" / "fraudTrain.csv"
TEST_DEFAULT = ROOT / "data" / "fraudTest.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "fraud_model.joblib"
TARGET = "is_fraud"

def prepare_features(frame):
    """Create model features and deliberately exclude direct personal identifiers."""
    df = frame.copy()
    dt = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
    dob = pd.to_datetime(df["dob"], errors="coerce")
    df["trans_hour"] = dt.dt.hour
    df["trans_dayofweek"] = dt.dt.dayofweek
    df["trans_month"] = dt.dt.month
    df["customer_age"] = ((dt - dob).dt.days / 365.25).clip(18, 100)
    # Haversine distance between customer and merchant coordinates (km).
    lat1 = np.radians(pd.to_numeric(df["lat"], errors="coerce"))
    lon1 = np.radians(pd.to_numeric(df["long"], errors="coerce"))
    lat2 = np.radians(pd.to_numeric(df["merch_lat"], errors="coerce"))
    lon2 = np.radians(pd.to_numeric(df["merch_long"], errors="coerce"))
    dlat, dlon = lat2-lat1, lon2-lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    df["customer_merchant_distance_km"] = 6371 * 2 * np.arcsin(np.sqrt(a.clip(0, 1)))
    # Keep useful behavioral/context features; remove names, card numbers,
    # exact street, transaction ID, raw coordinates and raw timestamps.
    features = df[[
        "amt", "city_pop", "trans_hour", "trans_dayofweek", "trans_month",
        "customer_age", "customer_merchant_distance_km",
        "merchant", "category", "gender", "state", "job"
    ]].copy()
    for col in ["merchant", "category", "gender", "state", "job"]:
        features[col] = features[col].fillna("Unknown").astype(str)
    numeric = ["amt", "city_pop", "trans_hour", "trans_dayofweek",
               "trans_month", "customer_age", "customer_merchant_distance_km"]
    for col in numeric:
        features[col] = pd.to_numeric(features[col], errors="coerce")
    return features

def load_csv(path):
    df = pd.read_csv(path, low_memory=False)
    if TARGET not in df.columns:
        raise ValueError(f"{path} must contain '{TARGET}' target column.")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    return df

def main():
    parser = argparse.ArgumentParser(description="Train/evaluate credit-card fraud detector.")
    parser.add_argument("--train", default=str(TRAIN_DEFAULT))
    parser.add_argument("--test", default=str(TEST_DEFAULT))
    args = parser.parse_args()
    train_df, test_df = load_csv(args.train), load_csv(args.test)
    y_train, y_test = train_df[TARGET], test_df[TARGET]
    X_train, X_test = prepare_features(train_df), prepare_features(test_df)
    numeric = ["amt", "city_pop", "trans_hour", "trans_dayofweek",
               "trans_month", "customer_age", "customer_merchant_distance_km"]
    categorical = ["merchant", "category", "gender", "state", "job"]
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore",
                                      min_frequency=20, max_categories=150), categorical)
    ])
    # SGD logistic classifier scales to the large supplied transaction dataset.
    classifier = SGDClassifier(loss="log_loss", class_weight="balanced",
                               max_iter=30, tol=1e-3, random_state=42,
                               n_jobs=-1, early_stopping=True,
                               validation_fraction=0.1, n_iter_no_change=5)
    model = Pipeline([("preprocess", preprocess), ("classifier", classifier)])
    print(f"Training rows: {len(X_train):,}; test rows: {len(X_test):,}")
    print(f"Fraud in training: {int(y_train.sum()):,} ({y_train.mean():.3%})")
    print(f"Fraud in test: {int(y_test.sum()):,} ({y_test.mean():.3%})")

    # Choose the alert threshold on a validation slice of the training set.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=17, stratify=y_train
    )
    model.fit(X_fit, y_fit)
    val_scores = model.predict_proba(X_val)[:, 1]
    p, r, thresholds = precision_recall_curve(y_val, val_scores)
    f1_values = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    best_index = int(np.nanargmax(f1_values))
    selected_threshold = float(thresholds[best_index])
    print(f"Validation-selected threshold (max F1): {selected_threshold:.6f}")
    print(f"Validation precision: {p[best_index]:.4f}; recall: {r[best_index]:.4f}; F1: {f1_values[best_index]:.4f}")

    # Refit using all training rows; the provided test set remains untouched.
    model.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]
    preds = (scores >= selected_threshold).astype(int)
    print(f"\\nROC-AUC: {roc_auc_score(y_test, scores):.4f}")
    print(f"Average precision / PR-AUC: {average_precision_score(y_test, scores):.4f}")
    print(f"\\nClassification report at validation-selected threshold {selected_threshold:.6f}:\\n",
          classification_report(y_test, preds, target_names=["Normal", "Fraud"],
                                zero_division=0))
    print("Confusion matrix [normal, fraud]:\\n", confusion_matrix(y_test, preds))
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": X_train.columns.tolist(),
                 "numeric": numeric, "categorical": categorical,
                 "threshold": selected_threshold}, MODEL_PATH)
    print(f"\\nSaved trained model: {MODEL_PATH}")

if __name__ == "__main__":
    main()

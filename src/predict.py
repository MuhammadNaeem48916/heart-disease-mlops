# src/predict.py
"""
Load a registered model from MLflow and make predictions.
Demonstrates the full MLOps loop: train → register → serve.
"""

import mlflow.sklearn
import pandas as pd
import sys

def predict(model_name, version, sample):
    model_uri = f"models:/{model_name}/{version}"
    print(f"\nLoading model: {model_uri}")
    model = mlflow.sklearn.load_model(model_uri)

    df = pd.DataFrame([sample])
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0]

    label = "Heart Disease" if prediction == 1 else "No Disease"

    print(f"\nPrediction  : {label}")
    print(f"Confidence  : {max(probability):.1%}")
    print(f"  No Disease    : {probability[0]:.1%}")
    print(f"  Heart Disease : {probability[1]:.1%}")
    return prediction, probability


if __name__ == "__main__":
    # sample patient — typical values from the dataset
    sample_patient = {
        "age":      63,
        "sex":      1,
        "cp":       3,
        "trestbps": 145,
        "chol":     233,
        "fbs":      1,
        "restecg":  0,
        "thalach":  150,
        "exang":    0,
        "oldpeak":  2.3,
        "slope":    0,
        "ca":       0,
        "thal":     1
    }

    model_name = sys.argv[1] if len(sys.argv) > 1 else \
                 "heart-disease-random_forest"
    version    = sys.argv[2] if len(sys.argv) > 2 else "1"

    predict(model_name, version, sample_patient)
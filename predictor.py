"""
Module 6: Churn Predictor
Predicts churn probability for new customers using the trained model.
"""

import pickle
import pandas as pd
import numpy as np


def load_model(path: str = "outputs/best_model.pkl") -> dict:
    """Load the saved best model from disk."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    print(f"[Predictor] Loaded model: {payload['name']}")
    return payload


def predict_churn(
    model,
    X: pd.DataFrame,
    threshold: float = 0.40,
) -> pd.DataFrame:
    """
    Predict churn risk for a set of preprocessed customers.

    Parameters
    ----------
    model     : Fitted scikit-learn / XGBoost model.
    X         : Preprocessed feature DataFrame.
    threshold : Probability cutoff to classify as 'High Risk'.

    Returns
    -------
    pd.DataFrame with ChurnProbability and RiskLevel columns.
    """
    proba = model.predict_proba(X)[:, 1]
    risk  = np.where(proba >= threshold, "High Risk ⚠️", "Low Risk ✅")

    result = X.copy()
    result["ChurnProbability"] = np.round(proba, 4)
    result["RiskLevel"]        = risk
    return result


def predict_single_customer(model, scaler, feature_columns: list) -> None:
    """
    Interactive single-customer churn prediction (demo / CLI usage).
    """
    print("\n" + "="*60)
    print("  SINGLE CUSTOMER CHURN PREDICTION")
    print("="*60)

    # Sample customer (edit values to test different profiles)
    sample = {
        "SeniorCitizen":  0,
        "Partner":        1,       # 1 = Yes
        "Dependents":     0,
        "tenure":         5,       # months (low = high risk)
        "PhoneService":   1,
        "PaperlessBilling": 1,
        "MonthlyCharges": 85.0,    # high charge = higher risk
        "TotalCharges":   425.0,
        # One-hot columns (must match training columns; set to 0 by default)
    }

    # Build a row with all training columns (zeros for OHE columns)
    row = {col: 0 for col in feature_columns}
    for k, v in sample.items():
        if k in row:
            row[k] = v

    # Set contract type (Month-to-month = high risk)
    contract_col = "Contract_Two year"
    if contract_col in row:
        row[contract_col] = 0   # Month-to-month → not Two year, not One year

    df_sample = pd.DataFrame([row])

    # Scale numeric
    from sklearn.preprocessing import StandardScaler
    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    num_present = [c for c in numeric if c in df_sample.columns]
    df_sample[num_present] = scaler.transform(df_sample[num_present])

    prob = model.predict_proba(df_sample)[0, 1]
    risk = "High Risk ⚠️" if prob >= 0.40 else "Low Risk ✅"

    print(f"\n  Customer Profile:")
    print(f"    Tenure        : {sample['tenure']} months")
    print(f"    MonthlyCharges: ${sample['MonthlyCharges']}")
    print(f"    Senior Citizen: {'Yes' if sample['SeniorCitizen'] else 'No'}")
    print(f"\n  Churn Probability : {prob:.1%}")
    print(f"  Risk Level        : {risk}")

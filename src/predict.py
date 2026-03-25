import os
import pickle
import pandas as pd

from preprocessing import align_features


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "models", "feature_columns.pkl")


def load_artifacts():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            f"Please run: python src/train.py"
        )

    if not os.path.exists(FEATURES_PATH):
        raise FileNotFoundError(
            f"Feature columns file not found: {FEATURES_PATH}\n"
            f"Please run: python src/train.py"
        )

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(FEATURES_PATH, "rb") as f:
        feature_columns = pickle.load(f)

    return model, feature_columns


def get_risk_level(prob: float) -> str:
    if prob < 0.30:
        return "Low"
    if prob < 0.70:
        return "Medium"
    return "High"

# Hàm này đưa ra hành động giữ chân khách hàng dựa trên:
# churn probability
# contract
# tenure
# tech support
# monthly charges
def get_retention_action(raw_input: dict, prob: float) -> str:
    contract = raw_input.get("Contract", "")
    tenure = raw_input.get("tenure", 0)
    tech_support = raw_input.get("TechSupport", "No")
    monthly_charges = raw_input.get("MonthlyCharges", 0)

    if prob >= 0.70:
        if contract == "Month-to-month":
            return "Offer discount to move customer to a longer-term plan."
        if tenure < 6:
            return "Provide onboarding support and engagement campaign."
        if tech_support == "No":
            return "Offer premium support or proactive customer service."
        if monthly_charges > 70:
            return "Review pricing or recommend a better-fit plan."
        return "Escalate to retention team for manual outreach."

    if prob >= 0.30:
        return "Monitor customer and send targeted retention email."

    return "No immediate action needed."


def predict_single(raw_input: dict) -> dict:
    # Load model và feature columns
    model, feature_columns = load_artifacts()

    input_df = pd.DataFrame([raw_input])
    aligned_df = align_features(input_df, feature_columns)

    churn_prob = float(model.predict_proba(aligned_df)[0][1])
    predicted_churn = int(churn_prob >= 0.5)
    risk_level = get_risk_level(churn_prob)
    action = get_retention_action(raw_input, churn_prob)

    return {
        "churn_probability": round(churn_prob, 4),
        "predicted_churn": predicted_churn,
        "risk_level": risk_level,
        "recommended_action": action
    }


if __name__ == "__main__":
    sample_customer = {
        "gender": "Female",
        "SeniorCitizen": "0",
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 5,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": 427.5
    }

    result = predict_single(sample_customer)
    print(result)
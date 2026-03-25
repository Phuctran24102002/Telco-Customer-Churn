import pandas as pd

TARGET_COL = "Churn"
ID_COL = "customerID"

# Load data
def load_data(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)

# Clean data
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # Create a copy to avoid fix directly into the original file
    df = df.copy()

    # Drop customerID because it's not important
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    # Convert TotalCharges into numeric column
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Drop NaN 
    df = df.dropna().copy()

    # Encode target Churn
    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if {"TotalCharges", "tenure"}.issubset(df.columns):
        df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    return df


def prepare_training_data(df: pd.DataFrame):
    df = clean_data(df)
    df = engineer_features(df)

    # One-hot encoding
    df_encoded = pd.get_dummies(df, drop_first=True)

    X = df_encoded.drop(columns=[TARGET_COL])
    y = df_encoded[TARGET_COL]

    return X, y, df_encoded


# Predict new data
def align_features(input_df: pd.DataFrame, feature_columns: list) -> pd.DataFrame:
    input_df = input_df.copy()

    if "TotalCharges" in input_df.columns:
        input_df["TotalCharges"] = pd.to_numeric(input_df["TotalCharges"], errors="coerce")

    if {"TotalCharges", "tenure"}.issubset(input_df.columns):
        input_df["AvgMonthlySpend"] = input_df["TotalCharges"] / input_df["tenure"].replace(0, 1)

    input_encoded = pd.get_dummies(input_df, drop_first=True)

    for col in feature_columns:
        if col not in input_encoded.columns:
            input_encoded[col] = 0

    input_encoded = input_encoded[feature_columns]

    return input_encoded
import json
import os
import pickle

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from preprocessing import load_data, prepare_training_data


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path to dataset
DATA_PATH = os.path.join(BASE_DIR, "data", "Telco-Customer-Churn.csv")

# Create models folder after training
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
FEATURES_PATH = os.path.join(MODELS_DIR, "feature_columns.pkl")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")


def main():
    # If there is no models folder, Python will create
    os.makedirs(MODELS_DIR, exist_ok=True)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    # Load data
    df = load_data(DATA_PATH)

    # Clean + Encode + Split X, y
    X, y, _ = prepare_training_data(df)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        # RandomForestClassifier is the main model to predict Churn
        ("model", RandomForestClassifier(random_state=42, n_jobs=-1))
    ])

    # Param_grid
    param_grid = {
        # n_estimators: Số cây trong random forest
        "model__n_estimators": [100, 200],
        # max_depth: độ sâu tối đa của cây
        "model__max_depth": [5, 10, None],
        # min_samples_split: số mẫu tối thiểu để tách node
        "model__min_samples_split": [2, 5],
        # min_samples_leaf: số mẫu tối thiểu ở node lá
        "model__min_samples_leaf": [1, 2]
    }

    # GridSearchCV
    grid = GridSearchCV(
        estimator=pipeline, param_grid=param_grid, cv=5, scoring="f1", n_jobs=-1, verbose=1
    )

    # Train grid search
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    # Predict on test set
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    # Ý nghĩa:
    # Accuracy: tỷ lệ dự đoán đúng
    # Precision: trong số khách dự đoán churn, bao nhiêu người churn thật
    # Recall: trong số khách churn thật, model bắt được bao nhiêu
    # F1-score: cân bằng precision và recall
    # ROC-AUC: đánh giá khả năng phân biệt hai lớp
    # Confusion matrix: bảng TP/TN/FP/FN
    # Classification report: bảng tổng hợp nhiều metric
    metrics = {
        "best_params": grid.best_params_,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True)
    }

    # Lưu model đã train thành file model.pkl
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_model, f)

    # Lưu danh sách cột features
    with open(FEATURES_PATH, "wb") as f:
        pickle.dump(list(X.columns), f)

    # Lưu metrics ra file JSON để sau này xem lại hoặc đưa vào app/dashboard.
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print("Training complete.")
    print(f"Dataset path: {DATA_PATH}")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Feature columns saved to: {FEATURES_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
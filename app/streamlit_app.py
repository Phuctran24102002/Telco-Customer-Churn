import os
import sys
import streamlit as st

# Vì file app nằm trong app/, còn predict.py nằm trong src/, nên phải thêm src vào đường dẫn import
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")

if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

# Để dùng model dự đoán từ app.
from predict import predict_single

# Thiết lập tiêu đề: tiêu đề tab và bố cục trang
st.set_page_config(page_title="Churn Prediction App", layout="centered")

# Tiêu đề app hiển thị phần giới thiệu cho người dùng.
st.title("Churn Prediction for SaaS / Subscription")
st.write("Enter customer information to estimate churn probability, risk level, and retention action.")

# Tạo form nhập dữ liệu
# Selectbox: tạo ô chọn
# Slider: tạo thanh kéo
# Number_input: tạo ô nhập số
with st.form("churn_form"):
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", ["0", "1"])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)

    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

    online_security = st.selectbox("Online Security", ["No internet service", "No", "Yes"])
    online_backup = st.selectbox("Online Backup", ["No internet service", "No", "Yes"])
    device_protection = st.selectbox("Device Protection", ["No internet service", "No", "Yes"])
    tech_support = st.selectbox("Tech Support", ["No internet service", "No", "Yes"])
    streaming_tv = st.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
    streaming_movies = st.selectbox("Streaming Movies", ["No internet service", "No", "Yes"])

    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0, step=0.5)
    total_charges = st.number_input("Total Charges", min_value=0.0, value=840.0, step=1.0)

    submitted = st.form_submit_button("Predict")

if submitted:
    raw_input = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    try:
        result = predict_single(raw_input)

        st.subheader("Prediction Result")
        st.metric("Churn Probability", f"{result['churn_probability']:.2%}")
        st.write(f"**Risk Level:** {result['risk_level']}")
        st.write(f"**Predicted Churn:** {'Yes' if result['predicted_churn'] == 1 else 'No'}")
        st.write(f"**Recommended Action:** {result['recommended_action']}")

    except FileNotFoundError as e:
        st.error(str(e))
        st.info("Run this command first from the project root:\n\npython src/train.py")

    except Exception as e:
        st.error(f"Unexpected error: {e}")
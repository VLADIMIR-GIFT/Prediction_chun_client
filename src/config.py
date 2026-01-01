from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_FILE = BASE_DIR / "data" / "telco_churn.csv"
MODEL_FILE = BASE_DIR / "model.pkl"
OUTPUT_FILE = BASE_DIR / "predictions.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET = "Churn"

CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
]

NUMERICAL_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

RISK_THRESHOLDS = {"critical": 0.7, "high": 0.4, "medium": 0.2}

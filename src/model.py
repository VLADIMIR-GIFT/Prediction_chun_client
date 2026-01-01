import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

from .config import MODEL_FILE, RANDOM_STATE, RISK_THRESHOLDS


def train_model(X_train, y_train):
    model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred, output_dict=True)
    }
    return metrics


def predict_churn(model, X):
    proba = model.predict_proba(X)[:, 1]
    pred = model.predict(X)
    return pred, proba


def classify_risk(probability):
    if probability >= RISK_THRESHOLDS["critical"]:
        return "CRITIQUE"
    elif probability >= RISK_THRESHOLDS["high"]:
        return "ELEVE"
    elif probability >= RISK_THRESHOLDS["medium"]:
        return "MOYEN"
    return "FAIBLE"


def generate_predictions_df(customer_ids, probabilities):
    df = pd.DataFrame({
        "customerID": customer_ids,
        "churn_probability": probabilities,
        "risk_level": [classify_risk(p) for p in probabilities]
    })
    df = df.sort_values("churn_probability", ascending=False)
    return df


def save_model(model, filepath=None):
    filepath = filepath or MODEL_FILE
    joblib.dump(model, filepath)


def load_model(filepath=None):
    filepath = filepath or MODEL_FILE
    return joblib.load(filepath)

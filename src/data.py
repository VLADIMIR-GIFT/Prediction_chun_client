import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import DATA_FILE, CATEGORICAL_COLS, TARGET, TEST_SIZE, RANDOM_STATE


def load_data(filepath=None):
    filepath = filepath or DATA_FILE
    return pd.read_csv(filepath)


def clean_data(df):
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["tenure"] == 0, "TotalCharges"] = 0
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


def encode_features(df):
    df = df.copy()
    encoders = {}
    
    cols_to_encode = CATEGORICAL_COLS + ["SeniorCitizen"]
    for col in cols_to_encode:
        if col in df.columns:
            encoders[col] = LabelEncoder()
            df[col] = encoders[col].fit_transform(df[col].astype(str))
    
    return df, encoders


def split_data(df):
    X = df.drop(["customerID", TARGET], axis=1, errors="ignore")
    y = df[TARGET]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def prepare_data(filepath=None):
    df = load_data(filepath)
    df = clean_data(df)
    return df

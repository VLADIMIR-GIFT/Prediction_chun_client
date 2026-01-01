import numpy as np


def create_features(df):
    df = df.copy()
    
    df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)
    df["AvgMonthlySpend"] = df["AvgMonthlySpend"].replace([np.inf, -np.inf], 0).fillna(0)
    
    df["ContractRisk"] = 0
    if "Contract" in df.columns:
        df.loc[df["Contract"] == "Month-to-month", "ContractRisk"] = 2
    if "PaymentMethod" in df.columns:
        df.loc[df["PaymentMethod"] == "Electronic check", "ContractRisk"] += 1
    
    service_cols = ["PhoneService", "OnlineSecurity", "OnlineBackup", 
                    "DeviceProtection", "TechSupport"]
    df["ServiceCount"] = 0
    for col in service_cols:
        if col in df.columns:
            df["ServiceCount"] += (
                (df[col] != "No") & 
                (df[col] != "No internet service") & 
                (df[col] != "No phone service")
            ).astype(int)
    
    return df


def get_feature_names():
    return {
        "AvgMonthlySpend": "Dépense mensuelle moyenne (TotalCharges / tenure)",
        "ContractRisk": "Score de risque contractuel (0-3)",
        "ServiceCount": "Nombre de services souscrits"
    }

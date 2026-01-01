import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import OUTPUT_FILE
from src.data import prepare_data, encode_features, split_data
from src.features import create_features
from src.model import (
    train_model, evaluate_model, predict_churn,
    generate_predictions_df, save_model
)


def main():
    print("=" * 50)
    print("PREDICTION DU CHURN CLIENT")
    print("=" * 50)
    
    print("\n[1/4] Chargement des données...")
    df = prepare_data()
    print(f"      {len(df)} clients chargés")
    
    print("\n[2/4] Feature engineering...")
    df = create_features(df)
    df, encoders = encode_features(df)
    X_train, X_test, y_train, y_test, scaler = split_data(df)
    print(f"      Train: {len(X_train)} | Test: {len(X_test)}")
    
    print("\n[3/4] Entraînement du modèle...")
    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    print(f"      ROC-AUC: {metrics['roc_auc']:.3f}")
    print(f"      Precision: {metrics['report']['1']['precision']:.3f}")
    print(f"      Recall: {metrics['report']['1']['recall']:.3f}")
    
    print("\n[4/4] Génération des prédictions...")
    _, probas = predict_churn(model, X_test)
    
    customer_ids = df.loc[X_test.index, "customerID"].values
    results = generate_predictions_df(customer_ids, probas)
    
    results.to_csv(OUTPUT_FILE, index=False)
    save_model(model)
    
    print(f"\n      Fichiers générés:")
    print(f"      - {OUTPUT_FILE}")
    print(f"      - model.pkl")
    
    print("\n" + "=" * 50)
    print("RÉSUMÉ")
    print("=" * 50)
    risk_counts = results["risk_level"].value_counts()
    for level in ["CRITIQUE", "ELEVE", "MOYEN", "FAIBLE"]:
        count = risk_counts.get(level, 0)
        print(f"  {level:10s}: {count:4d} clients")
    
    print("\nTerminé.")


if __name__ == "__main__":
    main()

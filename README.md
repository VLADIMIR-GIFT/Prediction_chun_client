# Prédiction du Churn Client

Système de machine learning pour prédire la probabilité qu'un client résilie son abonnement.

## Résultats

| Métrique | Score |
|----------|-------|
| ROC-AUC | 0.846 |
| Precision | 0.51 |
| Recall | 0.79 |

Le modèle détecte **79% des clients qui vont partir** (recall).

## Installation

```bash
pip install -r requirements.txt
python main.py
```

## Architecture

```
churn_project/
├── main.py              # Point d'entrée, lance le pipeline
├── requirements.txt     # Dépendances Python
├── data/
│   └── telco_churn.csv  # Dataset (7043 clients)
└── src/
    ├── config.py        # Paramètres du projet
    ├── data.py          # Chargement et nettoyage
    ├── features.py      # Création de features
    └── model.py         # Entraînement et prédictions
```

## Description des fichiers

### `main.py`
Pipeline principal en 4 étapes :
1. Charger et nettoyer les données
2. Créer les features et encoder
3. Entraîner le modèle
4. Générer les prédictions

### `src/config.py`
Configuration centralisée :
- Chemins des fichiers
- Colonnes du dataset
- Seuils de risque (critique > 70%, élevé > 40%, etc.)

### `src/data.py`
Fonctions de traitement des données :
- `load_data()` : charge le CSV
- `clean_data()` : corrige TotalCharges, encode le target
- `encode_features()` : transforme les catégories en nombres
- `split_data()` : sépare train/test (80/20)

### `src/features.py`
Création de 3 features métier :
- `AvgMonthlySpend` : dépense moyenne par mois
- `ContractRisk` : score selon type de contrat et paiement
- `ServiceCount` : nombre de services actifs

### `src/model.py`
Machine learning :
- `train_model()` : Logistic Regression avec class_weight="balanced"
- `evaluate_model()` : calcule ROC-AUC, precision, recall
- `classify_risk()` : attribue un niveau de risque
- `generate_predictions_df()` : crée le fichier de sortie

## Choix techniques

**Pourquoi Logistic Regression ?**
- Simple à expliquer en entretien
- Performant sur ce dataset (ROC-AUC 0.846)
- Interprétable : on peut voir l'impact de chaque variable
- Rapide à entraîner

**Pourquoi class_weight="balanced" ?**
- Le dataset est déséquilibré (27% de churn)
- Cette option donne plus de poids aux clients qui partent
- Améliore le recall (détection des churners)

## Outputs

Le script génère :
- `predictions.csv` : probabilité de churn par client
- `model.pkl` : modèle sauvegardé pour réutilisation

## Adaptation à d'autres données

Pour utiliser avec un nouveau dataset :

1. Modifier `config.py` :
```python
DATA_FILE = Path("nouveau_fichier.csv")
TARGET = "nom_colonne_cible"
CATEGORICAL_COLS = ["col1", "col2", ...]
```

2. Adapter `features.py` si les colonnes changent

3. Relancer `python main.py`

## Pour aller plus loin

- Ajouter une API avec FastAPI pour servir les prédictions
- Implémenter du sampling pour les gros datasets
- Ajouter SHAP pour l'interprétabilité détaillée

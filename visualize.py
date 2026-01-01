import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import matplotlib.pyplot as plt
from src.data import prepare_data
from src.config import OUTPUT_FILE


def plot_churn_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df["Churn"].value_counts()
    colors = ["#2ecc71", "#e74c3c"]
    ax.bar(["Non-Churn", "Churn"], [counts[0], counts[1]], color=colors)
    ax.set_ylabel("Nombre de clients")
    ax.set_title("Distribution du Churn dans le dataset")
    for i, v in enumerate([counts[0], counts[1]]):
        ax.text(i, v + 50, f"{v} ({v/len(df)*100:.1f}%)", ha="center")
    plt.tight_layout()
    plt.savefig("fig1_distribution.png", dpi=150)
    plt.show()


def plot_churn_by_contract(df):
    df_temp = df.copy()
    df_temp["Churn_label"] = df_temp["Churn"].map({0: "Non", 1: "Oui"})
    
    churn_rate = df_temp.groupby("Contract")["Churn"].mean() * 100
    
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#e74c3c", "#f39c12", "#2ecc71"]
    bars = ax.bar(churn_rate.index, churn_rate.values, color=colors)
    ax.set_ylabel("Taux de churn (%)")
    ax.set_title("Taux de churn par type de contrat")
    ax.set_ylim(0, 50)
    for bar, val in zip(bars, churn_rate.values):
        ax.text(bar.get_x() + bar.get_width()/2, val + 1, f"{val:.1f}%", ha="center")
    plt.tight_layout()
    plt.savefig("fig2_contract.png", dpi=150)
    plt.show()


def plot_tenure_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    churners = df[df["Churn"] == 1]["tenure"]
    non_churners = df[df["Churn"] == 0]["tenure"]
    
    axes[0].hist(non_churners, bins=30, alpha=0.7, color="#2ecc71", label="Non-Churn")
    axes[0].hist(churners, bins=30, alpha=0.7, color="#e74c3c", label="Churn")
    axes[0].set_xlabel("Ancienneté (mois)")
    axes[0].set_ylabel("Nombre de clients")
    axes[0].set_title("Distribution de l'ancienneté")
    axes[0].legend()
    
    axes[1].boxplot([non_churners, churners], tick_labels=["Non-Churn", "Churn"])
    axes[1].set_ylabel("Ancienneté (mois)")
    axes[1].set_title("Ancienneté par statut de churn")
    
    plt.tight_layout()
    plt.savefig("fig3_tenure.png", dpi=150)
    plt.show()


def plot_predictions_summary():
    if not OUTPUT_FILE.exists():
        print("Lancez d'abord: python main.py")
        return
    
    predictions = pd.read_csv(OUTPUT_FILE)
    risk_counts = predictions["risk_level"].value_counts()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    order = ["CRITIQUE", "ELEVE", "MOYEN", "FAIBLE"]
    colors = ["#e74c3c", "#f39c12", "#f1c40f", "#2ecc71"]
    values = [risk_counts.get(level, 0) for level in order]
    
    axes[0].bar(order, values, color=colors)
    axes[0].set_ylabel("Nombre de clients")
    axes[0].set_title("Répartition par niveau de risque")
    for i, v in enumerate(values):
        axes[0].text(i, v + 5, str(v), ha="center")
    
    axes[1].hist(predictions["churn_probability"], bins=30, color="#3498db", edgecolor="white")
    axes[1].axvline(x=0.7, color="#e74c3c", linestyle="--", label="Seuil critique (70%)")
    axes[1].axvline(x=0.4, color="#f39c12", linestyle="--", label="Seuil élevé (40%)")
    axes[1].set_xlabel("Probabilité de churn")
    axes[1].set_ylabel("Nombre de clients")
    axes[1].set_title("Distribution des probabilités prédites")
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig("fig4_predictions.png", dpi=150)
    plt.show()


def main():
    print("Chargement des données...")
    df = prepare_data()
    
    print("\n[1/4] Distribution du churn")
    plot_churn_distribution(df)
    
    print("\n[2/4] Churn par type de contrat")
    plot_churn_by_contract(df)
    
    print("\n[3/4] Distribution de l'ancienneté")
    plot_tenure_distribution(df)
    
    print("\n[4/4] Résumé des prédictions")
    plot_predictions_summary()
    
    print("\nGraphiques sauvegardés: fig1_*.png, fig2_*.png, fig3_*.png, fig4_*.png")


if __name__ == "__main__":
    main()

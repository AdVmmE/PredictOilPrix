import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

def plot_eda(df):
    """
    Génère des graphiques pour l'Analyse Exploratoire des Données (EDA).
    """
    os.makedirs('results', exist_ok=True)
    
    # 1. Heatmap de corrélation
    plt.figure(figsize=(10, 6))
    numeric_df = df.select_dtypes(include=['float64', 'int32', 'int64'])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Matrice de Corrélation des Caractéristiques")
    plt.savefig('results/eda_correlation.png')
    plt.close()

    # 2. Tendance temporelle
    plt.figure(figsize=(12, 6))
    plt.plot(df['Date'], df['Petrol_Price'], label='Prix Essence', color='blue')
    plt.plot(df['Date'], df['Crude_Oil'], label='Prix Pétrole Brut', color='orange', alpha=0.6)
    plt.title("Évolution du Prix de l'Essence vs Pétrole Brut")
    plt.xlabel("Date")
    plt.ylabel("Prix")
    plt.legend()
    plt.grid(True)
    plt.savefig('results/eda_trend.png')
    plt.close()

def plot_model_comparison(results_df):
    """
    Compare les performances des modèles de régression.
    """
    plt.figure(figsize=(10, 5))
    sns.barplot(x='Algorithme', y='R2_Score', data=results_df, palette='viridis')
    plt.title("Comparaison des Scores R² par Algorithme")
    plt.ylim(0, 1.1)
    plt.savefig('results/model_comparison_r2.png')
    plt.close()

def plot_predictions(y_test, predictions, model_name):
    """
    Graphique de Dispersion (Actual vs Predicted).
    """
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, predictions, alpha=0.5, color='teal')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Valeur Réelle')
    plt.ylabel('Valeur Prédite')
    plt.title(f'Prédictions vs Réalité - {model_name}')
    plt.savefig(f'results/preds_{model_name.lower().replace(" ", "_")}.png')
    plt.close()

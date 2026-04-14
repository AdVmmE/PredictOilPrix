import pandas as pd
import numpy as np
import os

def generate_petrol_data(days=1000, save_path='data/raw_petrol_data.csv'):
    """
    Génère un jeu de données synthétique basé sur des corrélations réelles.
    """
    np.random.seed(42)
    date_range = pd.date_range(start='2020-01-01', periods=days, freq='D')

    # Features: Pétrole Brut, Inflation, Taux USD
    # On simule une tendance à la hausse avec du bruit
    crude_oil = np.linspace(40, 110, days) + np.random.normal(0, 5, days)
    # Inflation entre 1.5% et 8.0%
    inflation = np.random.uniform(1.5, 8.0, days)
    # Taux USD (Index)
    usd_rate = np.random.uniform(0.8, 1.2, days)

    # Cible : Prix de l'essence (corrélation forte avec crude_oil)
    # Formule simplifiée : 0.5 * crude + 2 * inflation + 10 * usd + bruit
    petrol_price = (crude_oil * 0.5) + (inflation * 2) + (usd_rate * 10) + np.random.normal(0, 2, days)

    df = pd.DataFrame({
        'Date': date_range,
        'Crude_Oil': crude_oil,
        'Inflation': inflation,
        'USD_Rate': usd_rate,
        'Petrol_Price': petrol_price
    })

    # S'assurer que le dossier data existe
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Donnees generees et sauvegardees dans {save_path}")
    return df

if __name__ == "__main__":
    generate_petrol_data()

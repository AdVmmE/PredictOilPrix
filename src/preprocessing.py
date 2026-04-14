import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess_data(df):
    """
    Nettoie et prépare les données pour les modèles.
    """
    # 1. Gestion des valeurs manquantes (si il y en avait)
    df = df.dropna()

    # 2. Ingénierie des caractéristiques pour la classification
    # Est-ce que le prix a augmenté par rapport à la veille ?
    df['Price_Up'] = (df['Petrol_Price'].diff() > 0).astype(int)
    # Supprimer la première ligne qui a un NaN pour 'Price_Up'
    df = df.dropna().reset_index(drop=True)

    # 3. Sélection des caractéristiques (X) et de la cible (y)
    X = df[['Crude_Oil', 'Inflation', 'USD_Rate']]
    y_reg = df['Petrol_Price']
    y_cls = df['Price_Up']

    # 4. Split Train/Test
    X_train, X_test, y_reg_train, y_reg_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    _, _, y_cls_train, y_cls_test = train_test_split(X, y_cls, test_size=0.2, random_state=42)

    # 5. Normalisation (crucial pour KNN, SVM, K-Means)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return (X_train, X_test, X_train_scaled, X_test_scaled, 
            y_reg_train, y_reg_test, y_cls_train, y_cls_test, scaler)

if __name__ == "__main__":
    # Test rapide
    data = pd.read_csv('data/raw_petrol_data.csv')
    X_train, X_test, X_s_train, X_s_test, yr_train, yr_test, yc_train, yc_test, sc = preprocess_data(data)
    print("Pretraitement termine avec succes.")

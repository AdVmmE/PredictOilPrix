from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score, silhouette_score
import numpy as np
import joblib
import os

def train_regression_models(X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test):
    """
    Entraîne et évalue les modèles de régression.
    """
    models = {
        "Régression Linéaire": (LinearRegression(), X_train, X_test),
        "KNN": (KNeighborsRegressor(n_neighbors=5), X_train_scaled, X_test_scaled),
        "SVM (SVR)": (SVR(kernel='rbf'), X_train_scaled, X_test_scaled),
        "Arbre de Décision": (DecisionTreeRegressor(random_state=42), X_train, X_test)
    }

    results = []
    trained_models = {}

    for name, (model, xtr, xte) in models.items():
        model.fit(xtr, y_train)
        preds = model.predict(xte)
        
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        
        results.append({
            "Algorithme": name,
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2_Score": round(r2, 4)
        })
        trained_models[name] = model
        
        # Sauvegarde du modèle
        os.makedirs('models', exist_ok=True)
        joblib.dump(model, f'models/{name.lower().replace(" ", "_")}.pkl')

    return results, trained_models

def train_classification_model(X_train, X_test, y_train, y_test):
    """
    Entraîne la Régression Logistique pour la classification (Hausse/Baisse).
    """
    model = LogisticRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/logistic_regression.pkl')
    
    return {"Algorithme": "Régression Logistique", "Accuracy": round(acc, 4), "F1_Score": round(f1, 4)}

def perform_clustering(X_scaled):
    """
    Analyse par clustering avec K-Means.
    """
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, clusters)
    
    return clusters, round(score, 4)

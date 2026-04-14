import pandas as pd
import os
from src.data_manager import generate_petrol_data
from src.preprocessing import preprocess_data
from src.models import (train_regression_models, train_classification_model, 
                        perform_clustering)
from src.visualization import plot_eda, plot_model_comparison, plot_predictions

def main():
    print("Demarrage du projet de prediction des prix de l'essence...")

    # 1. Generation des donnees
    df = generate_petrol_data(days=1000)
    
    # 2. EDA (Analyse Exploratoire)
    print("Analyse exploratoire des donnees en cours...")
    plot_eda(df)

    # 3. Pretraitement
    print("Pretraitement des donnees...")
    (X_train, X_test, X_train_scaled, X_test_scaled, 
     y_reg_train, y_reg_test, y_cls_train, y_cls_test, scaler) = preprocess_data(df)

    # 4. Modeles de Regression
    print("Entrainement des modeles de regression...")
    reg_results, reg_models = train_regression_models(
        X_train, X_test, X_train_scaled, X_test_scaled, y_reg_train, y_reg_test
    )
    
    # Sauvegarde des résultats de régression
    results_df = pd.DataFrame(reg_results)
    results_df.to_csv('results/regression_metrics.csv', index=False)
    print("\nTableau de comparaison des modèles de régression :")
    print(results_df)

    # Visualisation des résultats
    plot_model_comparison(results_df)
    for name, model in reg_models.items():
        if name in ["KNN", "SVM (SVR)"]:
            preds = model.predict(X_test_scaled)
        else:
            preds = model.predict(X_test)
        plot_predictions(y_reg_test, preds, name)

    # 5. Modele de Classification
    print("\nEntrainement du modele de classification (Tendance)...")
    cls_result = train_classification_model(X_train, X_test, y_cls_train, y_cls_test)
    print(cls_result)

    # 6. Clustering
    print("\nAnalyse par clustering (K-Means)...")
    clusters, sil_score = perform_clustering(X_train_scaled)
    print(f"Score de Silhouette (K-Means) : {sil_score}")

    print("\nProjet termine avec succes ! Les resultats sont dans le dossier 'results/'.")

if __name__ == "__main__":
    main()

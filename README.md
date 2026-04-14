# 🏎️ Prédiction des Prix de l'Essence - Machine Learning

Ce projet est une solution complète de Machine Learning pour prédire les prix des carburants en fonction d'indicateurs économiques tels que le prix du pétrole brut (Crude Oil), l'inflation et le taux de change du dollar (USD).

## 📊 Objectifs du Projet
- Prédire le prix de l'essence à l'aide de plusieurs algorithmes.
- Comparer les performances des modèles de régression.
- Analyser les tendances de prix (Hausse/Baisse).
- Segmenter les périodes de marché par clustering.

## 🏗️ Structure du Projet
- `data/` : Contient le jeu de données généré (`raw_petrol_data.csv`).
- `src/` : Code source modulaire (génération, prétraitement, modèles, visualisation).
- `models/` : Modèles entraînés sauvegardés au format `.pkl`.
- `results/` : Graphiques d'analyse (EDA) et mesures de performance.
- `main.py` : Script principal pour exécuter tout le pipeline.

## 🤖 Algorithmes Utilisés

### 1. Régression Linéaire
- **Fonctionnement** : Cherche la meilleure droite passant par les points de données.
- **Utilisation** : Modèle de référence pour la prédiction continue du prix.

### 2. K-Nearest Neighbors (KNN)
- **Fonctionnement** : Prédit la valeur en se basant sur les 'K' voisins les plus proches dans l'espace des caractéristiques.
- **Utilisation** : Capture les relations locales non linéaires.

### 3. Support Vector Machine (SVR)
- **Fonctionnement** : Utilise des hyperplans pour ajuster les données dans un espace de grande dimension.
- **Utilisation** : Très robuste pour les données complexes.

### 4. Arbre de Décision
- **Fonctionnement** : Divise les données en branches selon des seuils optimaux (similaire à ID3/CART).
- **Utilisation** : Facile à interpréter mais sensible au surapprentissage.

### 5. Régression Logistique (Classification)
- **Fonctionnement** : Prédit la probabilité d'une classe (0 ou 1).
- **Utilisation** : Utilisée ici pour prédire si le prix va augmenter ou baisser demain (Tendance).

### 6. K-Means (Clustering)
- **Fonctionnement** : Regroupe les données en clusters basés sur la similarité.
- **Utilisation** : Segmentation du marché (exemple : Jours de prix élevés vs bas).

## 🚀 Comment Exécuter ?
1. Installez les dépendances :
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn joblib
   ```
2. Lancez le script principal :
   ```bash
   python main.py
   ```

## 🏆 Résultats & Conclusions
Les résultats détaillés et les graphiques sont générés automatiquement dans le dossier `/results`. En général, la **Régression Linéaire** et le **SVR** obtiennent les meilleurs scores car le prix de l'essence est fortement corrélé linéairement au prix du baril de pétrole.

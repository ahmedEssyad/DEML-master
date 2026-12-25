# Addiction aux réseaux sociaux chez les étudiants

Projet final de machine learning, groupe 13. À partir des habitudes d'un étudiant (temps passé sur les réseaux, sommeil, activité physique…), on prédit son niveau d'addiction : **faible**, **modéré** ou **élevé** (classification).

Application en ligne : https://mlptoject.streamlit.app

## Contenu

- `projet_ml_groupe13.ipynb` : le notebook du projet, de la problématique à la conclusion
- `data/raw/` : les données
- `src/preparation.py` : préparation des données et création des variables
- `src/entrainer.py` : entraînement et enregistrement du modèle
- `models/modele.joblib` : le modèle entraîné
- `app/app.py` : l'application web

## Installation

Python 3.12 est recommandé (version utilisée pour le projet). Python 3.15 ne convient pas : la version de scikit-learn demandée ne s'y installe pas.

Depuis la racine du projet :

```bash
python3.12 -m venv .venv       # Windows : py -3.12 -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

Ouvrir le notebook :

```bash
jupyter notebook projet_ml_groupe13.ipynb
```

Réentraîner le modèle (facultatif, il est déjà fourni) :

```bash
python src/entrainer.py
```

Lancer l'application, puis ouvrir l'adresse affichée dans le terminal :

```bash
streamlit run app/app.py --browser.gatherUsageStats false
```

L'application fonctionne en local et n'enregistre aucune donnée. L'option `--browser.gatherUsageStats false` désactive les statistiques d'usage de Streamlit.

## Limite

Le score d'addiction du jeu de données semble calculé par une formule. Les résultats ont un but pédagogique et ne constituent pas un diagnostic médical.

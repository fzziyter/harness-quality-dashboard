# Pilotage Qualité — Ligne d'assemblage

Analyse de la qualité opérationnelle et de la propagation des défauts sur une ligne d'assemblage à partir des données décrivant l'ensemble du processus industriel et ses différentes phases (`data/harness_observed.csv`), avec modélisation Random Forest, chaîne de Markov observée et tableau de bord Streamlit.

## Structure du projet

```text
├── data/
│   └── harness_observed.csv
├── artifacts/
│   └── tables/
├── src/
│   ├── schema.py
│   ├── metrics_observed.py
│   ├── markov_observed.py
│   ├── modeling.py
│   ├── run_pipeline.py
│   └── app_streamlit.py
├── requirements.txt
└── README.md
```

## Installation et environnement virtuel

```powershell
# 1. Créer l'environnement virtuel
python -m venv .venv

# 2. Activer l'environnement virtuel (PowerShell)
.\.venv\Scripts\Activate.ps1

# 3. Installer les dépendances
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Exécution

```powershell
# Calculer les indicateurs, transitions  et importances de variables
python src/run_pipeline.py

# Lancer le tableau de bord décisionnel
streamlit run src/app_streamlit.py
```
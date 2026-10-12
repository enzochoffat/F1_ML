# F1 PredictAI — Backlog de développement

## 1. Vision du produit

F1 PredictAI est une plateforme capable, au lancement, de :

1. déterminer automatiquement le prochain Grand Prix ;
2. déterminer l'état actuel du week-end ;
3. récupérer toutes les données disponibles à cet instant ;
4. construire les features appropriées sans fuite temporelle ;
5. charger le modèle ML champion depuis MLflow ;
6. produire une prédiction probabiliste du classement ;
7. enregistrer la prédiction et son contexte ;
8. utiliser LangGraph pour orchestrer le workflow ;
9. utiliser un LLM uniquement pour l'analyse et l'explication ;
10. comparer la prédiction au résultat réel après la course ;
11. historiser l'évolution des prédictions ;
12. exposer les résultats via API et dashboard.

---

# 2. Priorités

## P0 — Indispensable

Bloquant pour avoir un produit fonctionnel.

```text
P0 = architecture
P0 = data ingestion
P0 = dataset
P0 = feature engineering
P0 = validation temporelle
P0 = modèle baseline
P0 = modèle ML
P0 = MLflow
P0 = pipeline automatique
P0 = prediction snapshot
P0 = evaluation post-race
```

## P1 — Important

Permet de transformer le prototype en véritable projet portfolio.

```text
P1 = SHAP
P1 = probabilités calibrées
P1 = LangGraph
P1 = LangChain tools
P1 = LLM analyst
P1 = FastAPI
P1 = dashboard
P1 = Docker
P1 = tests d'intégration
```

## P2 — Bonus / avancé

À faire seulement quand le cœur est stable.

```text
P2 = scheduler
P2 = monitoring avancé
P2 = drift detection
P2 = CI/CD complet
P2 = news intelligence
P2 = retraining automatique
P2 = cloud deployment
```

---

# 3. Architecture cible du repository

```text
f1-predict-ai/
│
├── README.md
├── LICENSE
├── Makefile
├── pyproject.toml
├── .python-version
├── .gitignore
├── .env.example
├── docker-compose.yml
│
├── configs/
│   ├── application.yaml
│   ├── data.yaml
│   ├── features.yaml
│   ├── model.yaml
│   └── mlflow.yaml
│
├── src/
│   └── f1_predict/
│       │
│       ├── __init__.py
│       ├── __main__.py
│       │
│       ├── config/
│       │   ├── __init__.py
│       │   └── settings.py
│       │
│       ├── domain/
│       │   ├── __init__.py
│       │   ├── race.py
│       │   ├── session.py
│       │   ├── prediction.py
│       │   └── model.py
│       │
│       ├── data/
│       │   ├── __init__.py
│       │   ├── calendar.py
│       │   ├── fastf1_client.py
│       │   ├── openf1_client.py
│       │   ├── weather_client.py
│       │   ├── repository.py
│       │   └── validators.py
│       │
│       ├── features/
│       │   ├── __init__.py
│       │   ├── driver_features.py
│       │   ├── constructor_features.py
│       │   ├── circuit_features.py
│       │   ├── weekend_features.py
│       │   ├── weather_features.py
│       │   └── pipeline.py
│       │
│       ├── models/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── baseline.py
│       │   ├── xgboost_model.py
│       │   ├── lightgbm_model.py
│       │   ├── ranking_model.py
│       │   └── factory.py
│       │
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── metrics.py
│       │   ├── backtesting.py
│       │   ├── calibration.py
│       │   └── error_analysis.py
│       │
│       ├── mlflow/
│       │   ├── __init__.py
│       │   ├── tracking.py
│       │   ├── registry.py
│       │   └── artifacts.py
│       │
│       ├── prediction/
│       │   ├── __init__.py
│       │   ├── predictor.py
│       │   ├── snapshot.py
│       │   └── service.py
│       │
│       ├── orchestration/
│       │   ├── __init__.py
│       │   ├── state.py
│       │   ├── graph.py
│       │   ├── nodes.py
│       │   └── router.py
│       │
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── tools.py
│       │   ├── analyst.py
│       │   ├── prompts.py
│       │   └── report.py
│       │
│       ├── api/
│       │   ├── __init__.py
│       │   ├── main.py
│       │   ├── routes/
│       │   │   ├── races.py
│       │   │   ├── predictions.py
│       │   │   └── models.py
│       │   └── schemas.py
│       │
│       └── cli/
│           ├── __init__.py
│           └── commands.py
│
├── scripts/
│   ├── ingest_history.py
│   ├── build_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   └── predictions/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_baselines.ipynb
│   ├── 04_model_comparison.ipynb
│   └── 05_error_analysis.ipynb
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── data/
│   ├── features/
│   ├── models/
│   └── orchestration/
│
├── dashboard/
│   ├── app.py
│   ├── pages/
│   └── components/
│
├── docs/
│   ├── architecture.md
│   ├── data_sources.md
│   ├── feature_catalog.md
│   ├── model_card.md
│   ├── mlflow.md
│   ├── agent_architecture.md
│   └── adr/
│
└── .github/
    └── workflows/
        ├── tests.yml
        ├── lint.yml
        └── docker.yml
```

---

# 4. Principes d'architecture

## 4.1 Séparation des responsabilités

```text
data/
    récupère les données

features/
    transforme les données

models/
    prédit

evaluation/
    mesure

mlflow/
    trace et versionne

prediction/
    orchestre l'inférence métier

orchestration/
    pilote le workflow

agents/
    analyse et explique

api/
    expose le système

dashboard/
    visualise
```

Aucun module ne doit faire le travail d'un autre.

---

# 5. EPIC ARCH — Architecture et fondations

## ARCH-001 — Initialiser le projet

**Priorité : P0**

Créer le projet Python avec `pyproject.toml`.

### À faire

- environnement Python ;
- gestion des dépendances ;
- structure `src/` ;
- package principal `f1_predict` ;
- commande `python -m f1_predict`.

### Acceptation

```bash
python -m f1_predict
```

s'exécute sans erreur.

---

## ARCH-002 — Ajouter qualité de code

**P0**

Mettre en place :

```text
ruff
mypy
pytest
pre-commit
```

### Acceptation

```bash
ruff check .
mypy src/
pytest
```

passent sur le projet initial.

---

## ARCH-003 — Configuration centralisée

**P0**

Créer `Settings` avec `pydantic-settings`.

Configuration :

```text
application
data
ml
mlflow
api
llm
```

Les secrets ne doivent jamais être hardcodés.

---

## ARCH-004 — Logging

**P0**

Créer une stratégie de logging commune :

```text
INFO
WARNING
ERROR
DEBUG
```

Tous les services importants utilisent le logger du projet.

---

## ARCH-005 — Documentation architecture

**P1**

Créer :

```text
docs/architecture.md
```

avec :

- composants ;
- dépendances ;
- flux de données ;
- flux ML ;
- flux LangGraph ;
- flux MLflow.

---

# 6. EPIC DOMAIN — Modèles métier

## DOMAIN-001 — RaceContext

**P0**

Créer l'objet central :

```python
RaceContext
```

Contient notamment :

```text
season
round
grand_prix
country
circuit
start
end
has_sprint
current_state
completed_sessions
available_sessions
prediction_timestamp
```

### Acceptation

Tous les composants peuvent recevoir le contexte d'un GP sans reconstruire ces informations eux-mêmes.

---

## DOMAIN-002 — SessionState

**P0**

Enum :

```text
PRE_WEEKEND
PRACTICE
SPRINT_QUALIFYING
SPRINT
QUALIFYING
PRE_RACE
POST_RACE
```

---

## DOMAIN-003 — PredictionSnapshot

**P0**

Objet représentant une prédiction historique.

Contient :

```text
prediction_id
race_id
timestamp
state
model_name
model_version
feature_version
dataset_version
mlflow_run_id
predictions
probabilities
confidence
```

---

## DOMAIN-004 — ModelMetadata

**P1**

Décrire :

```text
model_name
version
algorithm
feature_version
training_period
metrics
```

---

# 7. EPIC DATA — Ingestion

## DATA-001 — Client calendrier

**P0**

Créer :

```python
RaceCalendar
```

API interne :

```python
get_season_calendar()
get_next_race()
get_race()
```

---

## DATA-002 — Détecter le prochain GP

**P0**

Entrée :

```text
current_datetime
```

Sortie :

```text
RaceContext
```

Le système doit identifier automatiquement le prochain événement pertinent.

---

## DATA-003 — Client FastF1

**P0**

Créer une abstraction autour de FastF1.

Ne jamais utiliser directement FastF1 dans tout le projet.

---

## DATA-004 — Client OpenF1

**P0**

Même principe :

```text
OpenF1Client
```

avec méthodes explicites.

---

## DATA-005 — Client météo

**P1**

Abstraction :

```python
get_forecast(race_context)
get_historical_weather(...)
```

---

## DATA-006 — Raw data repository

**P0**

Définir un système de stockage :

```text
data/raw/{season}/{race}/...
```

et métadonnées associées.

---

## DATA-007 — Data validation

**P0**

Vérifier :

- schéma ;
- types ;
- valeurs manquantes ;
- duplications ;
- cohérence temporelle ;
- cohérence pilote/équipe ;
- cohérence session.

---

## DATA-008 — Data provenance

**P1**

Chaque dataset doit connaître :

```text
source
retrieved_at
season
race
session
```

---

# 8. EPIC DATASET — Construction du dataset ML

## DS-001 — Définir la table principale

**P0**

Granularité :

```text
1 pilote × 1 Grand Prix
```

Clé logique :

```text
season
round
driver
```

---

## DS-002 — Construire les targets

**P0**

Target :

```text
finishing_position
```

et éventuellement :

```text
dnf
podium
top5
winner
```

---

## DS-003 — Dataset historique

**P0**

Construire un dataset historique complet pour entraîner les modèles.

---

## DS-004 — Dataset temporel

**P0**

Pour chaque ligne, conserver le timestamp de disponibilité des informations utilisées.

---

## DS-005 — Test anti-leakage

**P0**

Créer des tests qui détectent l'utilisation de données postérieures à la date de prédiction.

### Critère essentiel

Aucune feature utilisée pour une prédiction ne peut dépendre du résultat futur.

---

## DS-006 — Dataset versioning

**P1**

Identifier les datasets :

```text
dataset_v1
dataset_v2
...
```

---

# 9. EPIC FEATURES — Feature Engineering

## FE-001 — Driver features

**P0**

Créer :

```text
driver_avg_finish_last_3
driver_avg_finish_last_5
driver_avg_quali_last_3
driver_avg_quali_last_5
driver_points
driver_championship_position
driver_dnf_rate
driver_podium_rate
driver_position_gain
```

---

## FE-002 — Constructor features

**P0**

Créer :

```text
constructor_points
constructor_championship_position
constructor_avg_finish_last_3
constructor_avg_finish_last_5
constructor_avg_quali_last_5
constructor_dnf_rate
```

---

## FE-003 — Circuit features

**P0**

Créer les features liées au circuit et à l'historique du pilote/constructeur.

---

## FE-004 — Recent form

**P0**

Créer une mesure explicite de forme récente.

---

## FE-005 — Weekend features

**P0**

Si disponibles :

```text
FP pace
gap to leader
long-run pace
qualifying pace
sprint performance
grid position
```

---

## FE-006 — Weather features

**P1**

Ajouter :

```text
temperature
humidity
wind
rain_probability
```

---

## FE-007 — Missing features strategy

**P0**

Chaque feature optionnelle doit avoir une stratégie documentée :

```text
session unavailable
→ missing value
→ fallback
→ feature disabled
```

Pas de traitement implicite.

---

## FE-008 — Feature catalog

**P1**

Créer :

```text
docs/feature_catalog.md
```

avec :

```text
feature
definition
source
availability time
missing strategy
```

---

# 10. EPIC MODEL — Modélisation

## MODEL-001 — Interface modèle

**P0**

Créer :

```python
BaseRaceModel
```

avec :

```python
fit()
predict()
predict_proba()
save()
load()
```

---

## MODEL-002 — Baseline moyenne pilote

**P0**

Premier modèle minimal.

---

## MODEL-003 — Baseline dernière course

**P0**

Deuxième baseline.

---

## MODEL-004 — Baseline championnat

**P0**

Troisième baseline.

---

## MODEL-005 — XGBoost

**P0**

Premier vrai modèle ML.

---

## MODEL-006 — LightGBM

**P1**

Deuxième modèle boosting.

---

## MODEL-007 — Ranking model

**P1**

Tester la formulation ranking.

---

## MODEL-008 — Hyperparameter tuning

**P1**

Optimiser seulement après avoir obtenu une baseline crédible.

---

## MODEL-009 — Feature importance

**P1**

Produire :

```text
global feature importance
```

---

# 11. EPIC EVALUATION — Évaluation scientifique

## EVAL-001 — Métriques

**P0**

Implémenter :

```text
MAE
RMSE
Spearman
Kendall
Top-1
Top-3
```

---

## EVAL-002 — Probabilistic metrics

**P1**

Ajouter :

```text
Log Loss
Brier Score
```

---

## EVAL-003 — Walk-forward validation

**P0**

Créer :

```python
WalkForwardBacktester
```

---

## EVAL-004 — Backtest complet

**P0**

Exécuter les modèles sur des GP historiques sans accès aux données futures.

---

## EVAL-005 — Model comparison

**P0**

Produire une table :

```text
model
MAE
RMSE
Spearman
Kendall
Top1
Top3
LogLoss
```

---

## EVAL-006 — Calibration

**P1**

Évaluer la qualité des probabilités.

---

## EVAL-007 — Error analysis

**P1**

Identifier automatiquement les cas d'erreur importants :

```text
large position error
unexpected DNF
surprise podium
surprise winner
```

---

## EVAL-008 — Analyse par contexte

**P2**

Comparer les performances selon :

```text
circuit
driver
constructor
wet/dry
sprint/non-sprint
```

---

# 12. EPIC EXPLAINABILITY

## XAI-001 — SHAP

**P1**

Ajouter SHAP au modèle principal.

---

## XAI-002 — Driver explanation

Pour chaque pilote :

```text
expected position
positive factors
negative factors
```

---

## XAI-003 — Global explanation

Identifier les features les plus importantes sur l'ensemble du modèle.

---

## XAI-004 — Confidence

Définir une mesure de confiance globale et une représentation :

```text
HIGH
MEDIUM
LOW
```

---

# 13. EPIC MLFLOW

## MLFLOW-001 — MLflow Tracking

**P0**

Configurer MLflow.

---

## MLFLOW-002 — Tracking des entraînements

**P0**

Logger :

```text
model type
hyperparameters
feature version
dataset version
training period
```

---

## MLFLOW-003 — Tracking métriques

**P0**

Logger toutes les métriques principales.

---

## MLFLOW-004 — Tracking artifacts

**P0**

Enregistrer :

```text
model
predictions
feature importance
SHAP
plots
evaluation results
```

---

## MLFLOW-005 — Experiment structure

**P0**

Créer au minimum :

```text
f1_prediction_training
f1_prediction_backtesting
f1_prediction_inference
```

---

## MLFLOW-006 — Model Registry

**P0**

Créer :

```text
f1-race-predictor
```

---

## MLFLOW-007 — Champion model

**P0**

Définir une convention :

```text
f1-race-predictor@champion
```

Le système de prédiction ne charge que cette version.

---

## MLFLOW-008 — Model promotion

**P1**

Automatiser :

```text
candidate
    ↓
evaluation
    ↓
better than champion?
    ↓
promote
```

---

# 14. EPIC PREDICTION — Inférence

## PRED-001 — Predictor service

**P0**

Créer :

```python
RacePredictor
```

Responsable de :

```text
load model
prepare input
predict
format output
```

---

## PRED-002 — Probabilités de position

**P0**

Retourner pour chaque pilote :

```text
expected_position
P1
P2
...
Pn
```

---

## PRED-003 — Ranking final

**P0**

Transformer les sorties du modèle en classement cohérent.

---

## PRED-004 — PredictionSnapshot

**P0**

Sauvegarder chaque prédiction.

---

## PRED-005 — Prediction history

**P1**

Rendre plusieurs prédictions comparables :

```text
pre_weekend
FP1
sprint
qualifying
pre_race
```

---

# 15. EPIC ORCHESTRATION — LangGraph

## GRAPH-001 — PredictionState

**P1**

Créer l'état global du graphe.

---

## GRAPH-002 — Node discover race

**P1**

Node :

```text
discover_race
```

---

## GRAPH-003 — Node build context

**P1**

Node :

```text
build_race_context
```

---

## GRAPH-004 — Node collect data

**P1**

Node :

```text
collect_data
```

---

## GRAPH-005 — Node validate data

**P1**

Node :

```text
validate_data
```

---

## GRAPH-006 — Node feature engineering

**P1**

Node :

```text
build_features
```

---

## GRAPH-007 — Node load model

**P1**

Node :

```text
load_champion_model
```

---

## GRAPH-008 — Node prediction

**P1**

Node :

```text
predict
```

---

## GRAPH-009 — Router session state

**P1**

Déterminer automatiquement le chemin :

```text
PRE_WEEKEND
PRACTICE
SPRINT
QUALIFYING
PRE_RACE
POST_RACE
```

---

## GRAPH-010 — Persist graph state

**P2**

Ajouter persistance/reprise du workflow.

---

# 16. EPIC AGENT — LangChain / LLM

## AGENT-001 — Tool layer

**P1**

Créer des tools :

```text
get_next_race
get_race_context
get_sessions
get_driver_stats
get_constructor_stats
get_weather
get_prediction
get_model_metadata
get_feature_importance
get_previous_predictions
```

---

## AGENT-002 — F1 Analyst

**P1**

Créer l'agent d'analyse.

---

## AGENT-003 — Prediction explanation

**P1**

L'agent reçoit les sorties ML structurées et explique :

```text
why
key factors
uncertainties
```

---

## AGENT-004 — News analysis

**P2**

Ajouter l'analyse d'actualités.

Important : les informations extraites des news doivent être structurées avant d'être éventuellement utilisées comme features.

---

## AGENT-005 — Report generation

**P1**

Générer un rapport :

```text
Executive summary
Prediction
Key drivers
Uncertainties
Drivers to watch
Model information
```

---

# 17. EPIC API

## API-001 — FastAPI

**P1**

Créer le serveur.

---

## API-002 — Race endpoints

```text
GET /races/next
GET /races/{race_id}
```

---

## API-003 — Prediction endpoints

```text
GET /predictions/latest
GET /predictions/{race_id}
GET /predictions/{race_id}/history
```

---

## API-004 — Model endpoint

```text
GET /models/champion
```

---

## API-005 — Trigger prediction

```text
POST /predict
```

---

## API-006 — Healthcheck

```text
GET /health
```

---

# 18. EPIC DASHBOARD

## UI-001 — Home

Afficher :

```text
Next Grand Prix
Countdown
Current session state
Last prediction
Model version
```

---

## UI-002 — Race prediction

Afficher :

```text
Predicted ranking
Winner probabilities
Podium probabilities
Confidence
```

---

## UI-003 — Prediction evolution

Visualiser :

```text
pre-weekend
FP
sprint
qualifying
pre-race
```

---

## UI-004 — Explainability

Afficher les principaux facteurs expliquant la prédiction.

---

## UI-005 — Model performance

Afficher :

```text
MAE
Top-1
Top-3
Spearman
Kendall
```

---

## UI-006 — Historical predictions

Permettre de consulter :

```text
race
prediction
actual
error
model version
```

---

# 19. EPIC INFRA — Docker

## INFRA-001 — Dockerfile

Créer un environnement reproductible.

---

## INFRA-002 — Docker Compose

Services minimum :

```text
mlflow
postgres
storage
api
dashboard
```

---

## INFRA-003 — Persistent volumes

Persister :

```text
MLflow metadata
MLflow artifacts
application data
```

---

## INFRA-004 — Local developer environment

Objectif :

```bash
docker compose up
```

et environnement fonctionnel.

---

# 20. EPIC TEST — Tests

## TEST-001 — Unit tests data

Tester :

```text
calendar
clients
validators
```

---

## TEST-002 — Unit tests features

Tester chaque famille de features.

---

## TEST-003 — Unit tests models

Tester :

```text
fit
predict
predict_proba
save/load
```

---

## TEST-004 — Leakage tests

**Critique**

Créer des tests automatiques pour garantir l'intégrité temporelle.

---

## TEST-005 — Integration test

Pipeline :

```text
calendar
→ data
→ features
→ model
→ prediction
```

---

## TEST-006 — Graph test

Tester les différents chemins LangGraph.

---

## TEST-007 — End-to-end test

Un faux Grand Prix doit pouvoir parcourir tout le système.

---

# 21. EPIC AUTOMATION

## AUTO-001 — Détection de nouvelles sessions

**P2**

Détecter si de nouvelles données sont apparues depuis la dernière exécution.

---

## AUTO-002 — Scheduler

**P2**

Déclencher automatiquement le pipeline.

---

## AUTO-003 — Re-prediction

**P2**

Nouvelle prédiction si nouvelle information significative.

---

## AUTO-004 — Post-race evaluation

**P1**

Après la course :

```text
actual result
→ compare prediction
→ calculate metrics
→ MLflow
```

---

## AUTO-005 — Retraining

**P2**

Pipeline :

```text
new race
→ update dataset
→ retrain candidate
→ evaluate
→ compare champion
→ promote if better
```

---

# 22. EPIC MONITORING

## MON-001 — Prediction monitoring

Suivre :

```text
prediction error
```

---

## MON-002 — Data quality monitoring

Suivre :

```text
missing values
schema changes
API failures
```

---

## MON-003 — Feature drift

**P2**

Comparer :

```text
training distribution
vs
current distribution
```

---

## MON-004 — Model drift

**P2**

Surveiller la dégradation des métriques au fil des courses.

---

# 23. EPIC CI/CD

## CI-001 — Tests automatiques

À chaque PR :

```text
pytest
```

---

## CI-002 — Lint

```text
ruff
```

---

## CI-003 — Type checking

```text
mypy
```

---

## CI-004 — Docker build

Vérifier automatiquement que l'image se construit.

---

## CI-005 — Release

**P2**

Créer des releases versionnées.

---

# 24. EPIC DOCUMENTATION

## DOC-001 — README

Le README doit contenir :

```text
Problem
Architecture
Data
ML
MLflow
LangGraph
Results
Limitations
How to run
```

---

## DOC-002 — Architecture diagram

Diagramme :

```text
Data
 ↓
Features
 ↓
ML
 ↓
MLflow
 ↓
Prediction
 ↓
LangGraph
 ↓
LLM
 ↓
API
 ↓
Dashboard
```

---

## DOC-003 — Model Card

Documenter :

```text
model purpose
training data
features
metrics
limitations
known failure cases
```

---

## DOC-004 — ADR

Créer quelques Architecture Decision Records.

Exemples :

```text
ADR-001 — Pourquoi MLflow
ADR-002 — Pourquoi walk-forward validation
ADR-003 — Pourquoi séparer ML et LLM
ADR-004 — Pourquoi LangGraph
ADR-005 — Pourquoi probabilistic ranking
```

---

# 25. Dépendances entre Epics

Le graphe de dépendances est :

```text
ARCH
  │
  ▼
DOMAIN
  │
  ▼
DATA
  │
  ▼
DATASET
  │
  ▼
FEATURES
  │
  ▼
MODEL
  │
  ▼
EVALUATION
  │
  ├──────────────► XAI
  │
  ▼
MLFLOW
  │
  ▼
PREDICTION
  │
  ▼
ORCHESTRATION
  │
  ▼
AGENT
  │
  ├──────────────► API
  │                    │
  │                    ▼
  │                DASHBOARD
  │
  └──────────────► AUTOMATION
                       │
                       ▼
                    MONITORING
```

Docker et CI/CD viennent ensuite envelopper l'ensemble.

---

# 26. Roadmap de réalisation

## Sprint 1 — Fondations

Tickets :

```text
ARCH-001
ARCH-002
ARCH-003
ARCH-004
DOMAIN-001
DOMAIN-002
```

Objectif :

```text
Projet propre
+
configuration
+
logging
+
RaceContext
```

---

## Sprint 2 — Data

```text
DATA-001
DATA-002
DATA-003
DATA-004
DATA-006
DATA-007
```

Objectif :

```text
Je peux lancer le programme
→ trouver le prochain GP
→ récupérer les données
→ les stocker
→ vérifier leur qualité
```

---

## Sprint 3 — Dataset

```text
DS-001
DS-002
DS-003
DS-004
DS-005
DS-006
```

Objectif :

```text
dataset ML fiable
+
anti-leakage
+
versioning
```

---

## Sprint 4 — Features

```text
FE-001
FE-002
FE-003
FE-004
FE-005
FE-007
```

Objectif :

```text
RaceContext
+
raw data
→ features.parquet
```

---

## Sprint 5 — ML

```text
MODEL-001
MODEL-002
MODEL-003
MODEL-004
MODEL-005
```

et :

```text
EVAL-001
EVAL-003
EVAL-004
EVAL-005
```

Objectif :

> déterminer si un vrai modèle fait mieux que les baselines.

---

## Sprint 6 — Probabilités + explicabilité

```text
EVAL-002
EVAL-006
XAI-001
XAI-002
XAI-003
```

Objectif :

```text
prediction
+
probabilities
+
explanation
```

---

## Sprint 7 — MLflow

```text
MLFLOW-001
MLFLOW-002
MLFLOW-003
MLFLOW-004
MLFLOW-005
MLFLOW-006
MLFLOW-007
```

Objectif :

> chaque entraînement et chaque prédiction deviennent traçables.

---

## Sprint 8 — Automatic prediction

```text
PRED-001
PRED-002
PRED-003
PRED-004
PRED-005
```

Puis :

```text
DATA
→ CONTEXT
→ FEATURES
→ CHAMPION
→ PREDICTION
→ SNAPSHOT
→ MLFLOW
```

Objectif : **MVP complet**.

---

## Sprint 9 — LangGraph

```text
GRAPH-001
GRAPH-002
GRAPH-003
GRAPH-004
GRAPH-005
GRAPH-006
GRAPH-007
GRAPH-008
GRAPH-009
```

Objectif :

```text
python -m f1_predict
```

déclenche le graphe complet.

---

## Sprint 10 — LLM

```text
AGENT-001
AGENT-002
AGENT-003
AGENT-005
```

Objectif :

> transformer les résultats ML en analyse compréhensible.

---

## Sprint 11 — API + Dashboard

```text
API-001 → API-006
UI-001 → UI-006
```

Objectif :

> rendre le projet démontrable sans passer par le terminal.

---

## Sprint 12 — Production

```text
INFRA-001 → INFRA-004
TEST-001 → TEST-007
CI-001 → CI-004
AUTO-004
DOC-001 → DOC-004
```

Objectif :

> repository propre, reproductible et présentable.

---

# 27. MVP exact

Le premier vrai jalon n'est pas LangGraph.

Le MVP doit être :

```bash
python -m f1_predict
```

avec :

```text
✓ next GP detected
✓ RaceContext built
✓ available data detected
✓ data downloaded
✓ data validated
✓ features built
✓ champion model loaded
✓ prediction generated
✓ probabilities generated
✓ MLflow run created
✓ snapshot saved
```

Et obtenir :

```text
data/predictions/
    2026/
        singapore/
            latest.json
```

---

# 28. Definition of Done globale

Un ticket n'est terminé que si :

```text
[ ] code écrit
[ ] tests ajoutés
[ ] logging présent
[ ] configuration externalisée
[ ] documentation mise à jour si nécessaire
[ ] aucune donnée future utilisée
[ ] comportement reproductible
```

Pour les composants ML :

```text
[ ] métriques définies
[ ] expérience MLflow
[ ] artefacts enregistrés
[ ] version du dataset connue
[ ] version des features connue
```

Pour les composants LangGraph :

```text
[ ] état explicite
[ ] node déterministe lorsque possible
[ ] comportement LLM documenté
[ ] données structurées transmises au LLM
```

---

# 29. Structure des tickets

Chaque ticket pourra ensuite être écrit sous cette forme :

```text
ID:
Titre:
Epic:
Priorité:

Objectif:

Contexte:

Implémentation:
- ...
- ...
- ...

Fichiers concernés:
- ...

Dépendances:
- ...

Tests:
- ...

Critères d'acceptation:
- ...
- ...
- ...

Definition of Done:
- ...
```

---

# 30. Premier backlog à implémenter

Pour commencer immédiatement, je limiterais le sprint initial à ces 12 tickets :

```text
ARCH-001   Initialiser le projet
ARCH-002   Qualité de code
ARCH-003   Configuration centralisée
ARCH-004   Logging

DOMAIN-001 RaceContext
DOMAIN-002 SessionState

DATA-001   Client calendrier
DATA-002   Détection prochain GP
DATA-003   Client FastF1
DATA-004   Client OpenF1
DATA-006   Raw data repository
DATA-007   Data validation
```

Quand ces tickets sont terminés, on aura déjà la première brique réellement intéressante :

```text
python -m f1_predict

        ↓

"Quel est le prochain GP ?"

        ↓

RaceContext

        ↓

"Quelles données sont disponibles ?"

        ↓

Collecte

        ↓

Validation

        ↓

Données brutes prêtes pour le ML
```

À partir de là seulement, on attaque le dataset et le feature engineering.

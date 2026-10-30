# Plan détaillé — DS-003 : Dataset historique

> **Objectif** : Construire un dataset historique complet, sans fuite temporelle, partitionné par saison/round, prêt pour l'entraînement (baselines + ML).

---

## 1. État actuel (ce qui existe déjà)

| Composant | Fichier | Statut |
|-----------|---------|--------|
| `DatasetBuilder.build_historical()` | `src/f1_predict/dataset/builder.py:58-102` | ✅ Implémenté |
| Schéma `MainDatasetRow` (PK, target, features, provenance) | `src/f1_predict/dataset/schema.py:13-153` | ✅ Implémenté |
| Schéma Arrow + conversion Parquet | `src/f1_predict/dataset/schema.py:156-258` | ✅ Implémenté |
| I/O Parquet partitionné (season/round) + métadonnées + checksums | `src/f1_predict/dataset/io.py:26-160` | ✅ Implémenté |
| Filtrage temporel anti-leakage (`filter_historical_data`) | `src/f1_predict/dataset/temporal.py:14-74` | ✅ Implémenté |
| Logique sessions dispo par `SessionState` | `src/f1_predict/dataset/temporal.py:77-119` | ✅ Implémenté |
| Jointures features (driver/constructor/circuit/weekend) | `src/f1_predict/dataset/joins.py:1-79` | ✅ Implémenté |
| CLI `build_dataset.py --seasons` | `scripts/build_dataset.py:22-125` | ✅ Implémenté |
| Tests unitaires (keys, target, schema, joins, temporal) | `tests/unit/test_dataset_*.py` | ✅ Passent |

---

## 2. Travail restant — Vue d'ensemble

| # | Zone | Description | Priorité | Dépendances |
|---|------|-------------|----------|-------------|
| 2.1 | **FeaturePipeline** | Implémenter `src/f1_predict/features/pipeline.py` + modules FE-001 à FE-007 | **P0** | FE-001..FE-007 |
| 2.2 | **WeatherClient** | Implémenter `src/f1_predict/data/weather_client.py` | **P1** | — |
| 2.3 | **Intégration RawDataRepository** | `DatasetBuilder` doit lire via repository, pas FastF1 direct | **P0** | DATA-006 ✅ |
| 2.4 | **Récupération pilotes robuste** | Remplacer fallback vide par OpenF1 + cache | **P0** | DATA-004 |
| 2.5 | **Suivi sessions OpenF1** | Peupler `openf1_sessions_used` dans le dataset | **P0** | DATA-004 |
| 2.6 | **Build incrémental** | Implémenter `--incremental` (ne traiter que GP manquants) | **P1** | — |
| 2.7 | **Dataset versioning (DS-006)** | Stratégie de versioning `dataset_v1`, `dataset_v2`... | **P1** | — |
| 2.8 | **Stratégies features manquantes (FE-007)** | Documenter + implémenter fallback par feature | **P0** | FE-001..FE-007 |
| 2.9 | **Test d'intégration build complet** | `tests/integration/test_build_historical.py` | **P0** | 2.1-2.8 |
| 2.10 | **Validation anti-leakage complète** | Test que `build_historical` n'utilise jamais données futures | **P0** | DS-005 |

---

## 3. Détail par zone

### 3.1 FeaturePipeline (FE-001 à FE-007) — **P0**

**Fichier à créer** : `src/f1_predict/features/pipeline.py`

```python
class FeaturePipeline:
    def __init__(
        self,
        fastf1_client: FastF1Client,
        openf1_client: OpenF1Client,
        raw_store: RawDataRepository,
        settings: DataSettings,
    ): ...

    # --- FE-001 Driver features ---
    def compute_driver_features(
        self,
        drivers: list[dict],
        race_context: RaceContext,
        as_of: datetime,
    ) -> dict[str, dict]: ...

    # --- FE-002 Constructor features ---
    def compute_constructor_features(...): ...

    # --- FE-003 Circuit features ---
    def compute_circuit_features(...): ...

    # --- FE-004 Recent form ---
    def compute_recent_form(...): ...

    # --- FE-005 Weekend features ---
    def compute_weekend_features(
        self,
        drivers: list[dict],
        race_context: RaceContext,
        available_sessions: tuple[str, ...],
    ) -> dict[str, dict]: ...

    # --- FE-006 Weather features (P1) ---
    def compute_weather_features(...): ...

    # --- FE-007 Missing strategy ---
    def _apply_missing_strategy(self, feature_name: str, session_state: SessionState, value) -> Any: ...
```

**Modules features à créer** (selon architecture `src/f1_predict/features/`):
- `driver_features.py` — career stats, last N races, championship position
- `constructor_features.py` — constructor career, last N, championship
- `circuit_features.py` — driver/constructor circuit history
- `weekend_features.py` — FP1/FP2/FP3/Quali/Sprint/Grid pace, gaps
- `weather_features.py` — forecast + historical (via WeatherClient)
- `recent_form.py` — forme explicite (ex: EWMA sur derniers résultats)

**Sources de données** : lire depuis `RawDataRepository` (laps, results, drivers, weather) — **pas** FastF1 direct.

**Anti-leakage** : chaque feature doit recevoir `as_of` (prediction_timestamp) et utiliser `filter_historical_data` ou logique équivalente.

---

### 3.2 WeatherClient — **P1**

**Fichier à créer** : `src/f1_predict/data/weather_client.py`

```python
class WeatherClient:
    def get_forecast(self, race_context: RaceContext, as_of: datetime) -> dict: ...
    def get_historical_weather(self, race_context: RaceContext, session_name: str) -> list[dict]: ...
```

- Utiliser Open-Meteo API (gratuit, pas de clé)
- Cache via `RawDataRepository` (source="weather")
- Retourner dict compatible `MainDatasetRow` fields: `forecast_air_temp`, `forecast_track_temp`, `forecast_humidity`, `forecast_rain_prob`, `forecast_wind_speed`, `weather_available`

---

### 3.3 Intégration RawDataRepository dans DatasetBuilder — **P0**

**Modifications** : `src/f1_predict/dataset/builder.py`

| Méthode actuelle | Problème | Solution |
|------------------|----------|----------|
| `_get_drivers_for_race()` appelle `self._fastf1.get_session(FP1)` | Bypass repository, pas de cache unifié | Lire `drivers` depuis `raw_store.load(source="fastf1", endpoint="drivers", ...)` |
| `_build_target()` appelle `self._fastf1.get_session(Race)` | Idem | Lire `results_df` depuis `raw_store.load(source="fastf1", endpoint="session_info"/"results", ...)` |
| FeaturePipeline stub appelle rien | Features vides | Voir 3.1 |

**Nouvelle logique** :
```python
def _get_drivers_for_race(self, race_context: RaceContext) -> list[dict]:
    # 1. Essayer raw_store (FastF1 drivers endpoint)
    doc = self._raw_store.load(
        source="fastf1", endpoint="drivers",
        params={"session": "FP1"},
        race_context=race_context, session_name="FP1"
    )
    if doc and doc.payload:
        return doc.payload
    # 2. Fallback OpenF1
    drivers = self._openf1.get_drivers(race_context.season, race_context.round)
    if drivers:
        return drivers
    # 3. Dernier recours: FastF1 direct (avec log warning)
    ...
```

---

### 3.4 Récupération pilotes robuste — **P0**

**Fichier** : `src/f1_predict/dataset/builder.py:_get_drivers_for_race`

- Implémenter fallback OpenF1 (`OpenF1Client.get_drivers(season, round)`)
- Si OpenF1 échoue → FastF1 direct (dernier recours)
- Logger la source utilisée pour traçabilité (`fastf1_sessions_used` / `openf1_sessions_used`)

---

### 3.5 Suivi sessions OpenF1 — **P0**

Dans `_build_rows_for_race`, peupler :
```python
"openf1_sessions_used": list(openf1_sessions_retrieved),  # ex: ["laps", "position", "intervals"]
```

Nécessite que `FeaturePipeline` / `DatasetBuilder` trackent quels endpoints OpenF1 ont été appelés.

---

### 3.6 Build incrémental (`--incremental`) — **P1**

**Fichiers** : `scripts/build_dataset.py`, `src/f1_predict/dataset/builder.py`

**Logique** :
```python
def build_historical_incremental(
    self,
    seasons: list[int],
    output_dir: Path,
    ...
) -> pd.DataFrame:
    # 1. Lister partitions existantes
    existing = set()
    for season_dir in output_dir.glob("season=*"):
        for round_dir in season_dir.glob("round=*"):
            existing.add((int(season_dir.name.split("=")[1]), int(round_dir.name.split("=")[1])))

    # 2. Pour chaque saison, ne traiter que rounds manquants
    for season in seasons:
        calendar = self._calendar.get_season_calendar(season)
        for event in calendar:
            if (season, event.round) in existing:
                continue  # skip
            # ... build race
```

**CLI** : `--incremental` active ce mode.

---

### 3.7 Dataset Versioning (DS-006) — **P1**

**Fichiers** : `src/f1_predict/dataset/schema.py`, `src/f1_predict/dataset/io.py`, `scripts/build_dataset.py`

**Stratégie** :
- `DATASET_VERSION = "v1"` incrémenté à chaque changement **schéma** (ajout/suppression colonnes, types)
- `FEATURE_VERSION = "v1"` incrémenté à chaque changement **logique features** (nouvelle feature, changement calcul)
- Les deux stockés dans :
  - Nom dossier sortie : `dataset_{dataset_version}/`
  - Métadonnées partition : `dataset_version`, `feature_version`
  - Schéma Arrow : `metadata` avec fingerprint

**Règle** : Changement schéma → `dataset_version++`, `feature_version` reset à `v1`. Changement feature seulement → `feature_version++`.

---

### 3.8 Stratégies features manquantes (FE-007) — **P0**

**Documentation** : `docs/feature_catalog.md` (à créer)

**Implémentation** : dans `FeaturePipeline._apply_missing_strategy()`

| Feature | Session indisponible | Stratégie |
|---------|---------------------|-----------|
| `fp1_best_lap` | PRE_WEEKEND, PRACTICE (pas encore FP1) | `None` + `fp1_available=False` |
| `quali_position` | PRE_WEEKEND..FP3 | `None` + `quali_available=False` |
| `driver_avg_finish_last_3` | Rookie (pas d'historique) | `None` (pas de fallback global) |
| `forecast_rain_prob` | Météo indisponible | `None` + `weather_available=False` |

**Règle** : Jamais de fallback implicite (moyenne globale, 0, etc.). La colonne `_available` indique si la feature est renseignée.

---

### 3.9 Test d'intégration build complet — **P0**

**Fichier à créer** : `tests/integration/test_build_historical.py`

```python
def test_build_historical_season_2023():
    # Utilise calendrier statique (fixtures) + raw_store mocké
    # Vérifie:
    # - Partition créée pour chaque GP POST_RACE
    # - N lignes = n pilotes engagés
    # - Target renseigné (finishing_position, dnf, podium, etc.)
    # - Aucune feature weekend renseignée pour PRE_RACE (car is_training=True -> POST_RACE)
    # - Checksum métadonnées valide
    # - PK unique
```

**Fixtures nécessaires** :
- `tests/fixtures/calendar/2023/calendar.json` (calendrier 2023 complet)
- `tests/fixtures/raw/2023/...` données brutes mockées (laps, results, drivers, weather)

---

### 3.10 Validation anti-leakage complète (DS-005) — **P0**

**Fichier à créer** : `tests/integration/test_temporal_leakage_historical.py`

```python
def test_historical_build_no_future_data():
    # Build dataset pour 2023
    # Pour chaque ligne:
    #   - Vérifier que toutes les features temporelles (laps, weather, etc.)
    #     ont un timestamp <= prediction_timestamp - 5min
    #   - Vérifier que target (finishing_position) n'est PAS utilisé comme feature
    #   - Vérifier que features "current championship position" correspondent
    #     à l'état AVANT la course (pas après)
```

---

## 4. Ordre d'exécution recommandé

```
1. 3.1 FeaturePipeline (FE-001 à FE-007) — noyau du dataset
2. 3.2 WeatherClient — pour features météo
3. 3.3 Intégration RawDataRepository — lire depuis repo unifié
4. 3.4 Récupération pilotes robuste — élimine fallback vide
5. 3.5 Suivi sessions OpenF1 — traçabilité complète
6. 3.8 Stratégies features manquantes — robustesse
7. 3.7 Dataset versioning — gouvernance
8. 3.6 Build incrémental — DX
9. 3.9 Test intégration build historique — validation
10. 3.10 Test anti-leakage — sécurité critique
```

---

## 5. Critères d'acceptation DS-003

```bash
# 1. Build historique complet 2023-2024
python -m f1_predict.cli.commands build-dataset --seasons 2023 2024

# 2. Sortie attendue
data/processed/dataset_v1/
  season=2023/
    round=01/  main.parquet + main.parquet.meta.json
    round=02/  ...
    ...
  season=2024/
    ...

# 3. Validation contenu
# - Chaque partition: 20 lignes (20 pilotes) ± quelques DNS
# - Colonnes target renseignées pour POST_RACE
# - PK (season, round, driver_code) unique
# - Aucune feature weekend pour GP sans session correspondante (_available=False)
# - data_retrieved_at, fastf1_sessions_used, openf1_sessions_used peuplés

# 4. Tests passent
pytest tests/unit/test_dataset_*.py tests/integration/test_build_historical.py tests/integration/test_temporal_leakage_historical.py -v

# 5. Incrémental fonctionne
python -m f1_predict.cli.commands build-dataset --seasons 2023 2024 --incremental
# → Ne retraite que les GP ajoutés depuis dernier run
```

---

## 6. Questions / Points de décision

| # | Question | Options | Recommandation |
|---|----------|---------|----------------|
| 1 | **Saisons par défaut** pour `build_historical` ? | Config `data.season` seul vs liste configurable | Liste configurable via CLI `--seasons`, défaut = `[settings.data.season]` |
| 2 | **Drivers sans FP1** (ex: pilote remplaçant en course) ? | Exclure la ligne / garder avec driver_number seulement | Garder la ligne, `driver_code` depuis `results_df` (Race), flag `driver_from_race_only=True` |
| 3 | **Format sortie** unique ? | Parquet partitionné (actuel) + option CSV consolidé | Garder Parquet partitionné uniquement (performant, typé). CSV à la demande via script séparé. |
| 4 | **Gestion GP annulés** (ex: 2020 COVID) ? | Skip silencieux / ligne avec target null / métadonnée `cancelled=True` | Skip + log warning. Ne pas créer partition. |
| 5 | **Parallélisation** build historique ? | Non (séquentiel OK pour 20-24 GP/saison) / ThreadPool pour I/O | Séquentiel d'abord. Paralléliser plus tard si bottleneck I/O (lecture raw_store). |

---

## 7. Estimation effort

| Zone | Complexité | Jours estimés |
|------|------------|---------------|
| 3.1 FeaturePipeline (FE-001..007) | Élevée | 5-7 |
| 3.2 WeatherClient | Moyenne | 1-2 |
| 3.3 RawDataRepository integration | Moyenne | 1-2 |
| 3.4 Drivers robuste | Faible | 0.5 |
| 3.5 OpenF1 sessions tracking | Faible | 0.5 |
| 3.6 Incremental build | Faible | 0.5 |
| 3.7 Dataset versioning | Faible | 0.5 |
| 3.8 Missing strategies | Moyenne | 1-2 |
| 3.9 Integration test | Moyenne | 1-2 |
| 3.10 Leakage test | Moyenne | 1-2 |
| **Total** | | **12-19 jours** |

---

## 8. Fichiers à créer / modifier

### Nouveaux fichiers
```
src/f1_predict/features/pipeline.py
src/f1_predict/features/driver_features.py
src/f1_predict/features/constructor_features.py
src/f1_predict/features/circuit_features.py
src/f1_predict/features/weekend_features.py
src/f1_predict/features/weather_features.py
src/f1_predict/features/recent_form.py
src/f1_predict/data/weather_client.py
docs/feature_catalog.md
tests/integration/test_build_historical.py
tests/integration/test_temporal_leakage_historical.py
tests/fixtures/calendar/2023/calendar.json
tests/fixtures/raw/2023/... (mock data)
```

### Fichiers à modifier
```
src/f1_predict/dataset/builder.py          # _get_drivers_for_race, _build_target, openf1 tracking
src/f1_predict/dataset/schema.py           # DATASET_VERSION, FEATURE_VERSION constants
src/f1_predict/dataset/io.py               # versioning dans metadata
scripts/build_dataset.py                   # --incremental, versioning
src/f1_predict/features/__init__.py        # exports
```

---

## 9. Commandes de validation (à lancer après implémentation)

```bash
# Lint + typecheck
ruff check src/f1_predict/dataset src/f1_predict/features
mypy src/f1_predict/dataset src/f1_predict/features

# Tests unitaires
pytest tests/unit/test_dataset_*.py -v

# Tests intégration
pytest tests/integration/test_build_historical.py tests/integration/test_temporal_leakage_historical.py -v

# Build réel (nécessite FastF1 cache + données)
python -m f1_predict.cli.commands build-dataset --seasons 2023 --dataset-version v1 --feature-version v1
```

---

## 10. Notes importantes

1. **Pas de fuite temporelle** : C'est la règle #1. Toute feature calculée pour un GP historique doit utiliser **uniquement** les données disponibles **avant** `prediction_timestamp` (date de la course pour POST_RACE, ou date inférence pour temps réel).

2. **Repository unifié** : `DatasetBuilder` ne doit **jamais** appeler `fastf1_client.get_session()` directement. Tout doit passer par `RawDataRepository.load()` pour bénéficier du cache, de la provenance et de la validation.

3. **Features optionnelles** : Chaque feature weekend/météo doit avoir son flag `_available`. Le modèle doit apprendre à gérer les `None` (via missing indicator ou imputation explicite ultérieure).

4. **Versioning** : `dataset_version` change = rupture schéma (réentraînement requis). `feature_version` change = même schéma, features différentes (réentraînement recommandé).

5. **Tests fixtures** : Utiliser des données mockées pour les tests d'intégration (pas d'appel réseau). Le calendrier 2023 complet en JSON statique suffit.

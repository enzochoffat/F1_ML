# Feature Catalog — F1 PredictAI

Version: `feature_version=v1`
Dataset: `dataset_version=v1`

---

## Convention de nommage
- `driver_*` : features pilote
- `constructor_*` : features constructeur
- `*_circuit_*` : features circuit
- `fp*`, `quali_*`, `sprint_*`, `grid_*` : features week-end
- `forecast_*` : météo
- `*_available` : flag booléen (True = feature renseignée)

---

## Driver Features (FE-001)

| Feature | Description | Source | Disponibilité | Missing Strategy |
|---------|-------------|--------|---------------|------------------|
| `driver_career_races` | Nb courses carrière | FastF1 results_df | Toujours (si historique) | `None` si rookie |
| `driver_career_wins` | Victoires carrière | FastF1 results_df | Toujours | `None` |
| `driver_career_podiums` | Podiums carrière | FastF1 results_df | Toujours | `None` |
| `driver_career_points` | Points carrière | FastF1 results_df | Toujours | `None` |
| `driver_avg_finish_last_3` | Moyenne position 3 dernières courses | FastF1 results_df | ≥1 course historique | `None` si <1 course |
| `driver_avg_finish_last_5` | Moyenne position 5 dernières courses | FastF1 results_df | ≥1 course historique | `None` si <1 course |
| `driver_avg_quali_last_3` | Moyenne position quali 3 dernières | FastF1 quali results | ≥1 quali historique | `None` (TODO v2) |
| `driver_avg_quali_last_5` | Moyenne position quali 5 dernières | FastF1 quali results | ≥1 quali historique | `None` (TODO v2) |
| `driver_dnf_rate_last_10` | Taux DNF 10 dernières courses | FastF1 results_df | ≥1 course historique | `None` |
| `driver_podium_rate_last_10` | Taux podium 10 dernières | FastF1 results_df | ≥1 course historique | `None` |
| `driver_position_gain_last_5` | Gain moyen position (grid→finish) 5 dernières | FastF1 grid+race | ≥1 course avec grid | `None` (TODO v2) |
| `driver_recent_form_ewma` | EWMA (α=0.3) positions 5 dernières | FastF1 results_df | ≥1 course historique | `None` |
| `driver_championship_position_current` | Position championnat avant GP | Ergast/OpenF1 standings | Si standings dispo | `None` (TODO v2) |
| `driver_points_current` | Points championnat avant GP | Ergast/OpenF1 standings | Si standings dispo | `None` (TODO v2) |

---

## Constructor Features (FE-002)

| Feature | Description | Source | Disponibilité | Missing Strategy |
|---------|-------------|--------|---------------|------------------|
| `constructor_career_wins` | Victoires constructeur | FastF1 results_df | Toujours | `None` |
| `constructor_career_podiums` | Podiums constructeur | FastF1 results_df | Toujours | `None` |
| `constructor_avg_finish_last_3` | Moyenne finish constructeur 3 dernières | FastF1 results_df | ≥1 course | `None` |
| `constructor_avg_finish_last_5` | Moyenne finish constructeur 5 dernières | FastF1 results_df | ≥1 course | `None` |
| `constructor_avg_quali_last_5` | Moyenne quali constructeur 5 dernières | FastF1 quali results | ≥1 quali | `None` (TODO v2) |
| `constructor_dnf_rate_last_10` | Taux DNF constructeur 10 dernières | FastF1 results_df | ≥1 course | `None` |
| `constructor_championship_position_current` | Position championnat constructeur | Ergast/OpenF1 | Si dispo | `None` (TODO v2) |
| `constructor_points_current` | Points championnat constructeur | Ergast/OpenF1 | Si dispo | `None` (TODO v2) |

---

## Circuit Features (FE-003)

| Feature | Description | Source | Disponibilité | Missing Strategy |
|---------|-------------|--------|---------------|------------------|
| `driver_circuit_avg_finish` | Moyenne finish pilote sur ce circuit | FastF1 results_df | Si pilote a couru ici | `None` |
| `driver_circuit_races` | Nb courses pilote sur ce circuit | FastF1 results_df | Toujours | `0` |
| `driver_circuit_podiums` | Podiums pilote sur ce circuit | FastF1 results_df | Si pilote a couru ici | `0` |
| `constructor_circuit_avg_finish` | Moyenne finish constructeur sur ce circuit | FastF1 results_df | Si constructeur a couru ici | `None` |
| `constructor_circuit_races` | Nb courses constructeur sur ce circuit | FastF1 results_df | Toujours | `0` |

---

## Weekend Features (FE-005)

| Feature | Description | Session requise | `_available` flag | Missing Strategy |
|---------|-------------|-----------------|-------------------|------------------|
| `fp1_best_lap` | Meilleur tour FP1 (sec) | FP1 terminée | `fp1_available` | `None` + `False` |
| `fp2_best_lap` | Meilleur tour FP2 (sec) | FP2 terminée | `fp2_available` | `None` + `False` |
| `fp3_best_lap` | Meilleur tour FP3 (sec) | FP3 terminée | `fp3_available` | `None` + `False` |
| `quali_position` | Position qualification | Quali terminée | `quali_available` | `None` + `False` |
| `quali_gap_to_pole` | Écart à la pole (sec) | Quali terminée | `quali_available` | `None` + `False` |
| `sprint_position` | Position course sprint | Sprint terminée | `sprint_available` | `None` + `False` |
| `sprint_grid_position` | Position grille sprint | Sprint terminée | `sprint_available` | `None` + `False` |
| `sprint_points` | Points sprint | Sprint terminée | `sprint_available` | `None` + `False` |
| `sprint_fastest_lap` | Meilleur tour sprint | Sprint terminée | `sprint_available` | `None` + `False` |
| `grid_position` | Position grille finale | Quali ou Sprint terminée | `grid_available` | `None` + `False` |

---

## Weather Features (FE-006)

| Feature | Description | Source | Disponibilité | Missing Strategy |
|---------|-------------|--------|---------------|------------------|
| `forecast_air_temp` | Temp air prévue (°C) | Open-Meteo | Si API répond | `None` + `False` |
| `forecast_track_temp` | Temp piste prévue (°C) | Estimation air+12°C | Si API répond | `None` + `False` |
| `forecast_humidity` | Humidité prévue (%) | Open-Meteo | Si API répond | `None` + `False` |
| `forecast_rain_prob` | Probabilité pluie (0-1) | Open-Meteo | Si API répond | `None` + `False` |
| `forecast_wind_speed` | Vent prévu (m/s) | Open-Meteo | Si API répond | `None` + `False` |

---

## Provenance (DATA-008)

| Feature | Description |
|---------|-------------|
| `data_retrieved_at` | Timestamp récupération données (UTC) |
| `fastf1_sessions_used` | Liste sessions FastF1 utilisées |
| `openf1_sessions_used` | Liste endpoints OpenF1 utilisés |
| `weather_source` | Source météo ("open-meteo", "fastf1", "none") |

---

## Règles FE-007 (Missing Strategy)

1. **Jamais de fallback implicite** (moyenne globale, 0, -1, etc.)
2. **Flag `_available` obligatoire** pour chaque feature optionnelle
3. **Documentation** : chaque feature doit avoir sa stratégie dans ce catalog
4. **Modèle** : doit gérer `None` nativement (missing indicator, arbre de décision, ou imputation explicite en amont)

from __future__ import annotations

import pandas as pd

from f1_predict.config.logging import get_logger

PK = ["season", "round", "driver_code"]
LOGGER = get_logger(__name__)


def _validate_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: list[str],
    how: str,
    name: str,
) -> pd.DataFrame:
    """Validation post-jointure : pas de duplication/perte inattendue."""
    initial = len(left)
    result = left.merge(right, on=on, how=how, validate="m:1" if how == "left" else "1:1")
    final = len(result)

    if how == "left" and final != initial:
        LOGGER.warning(
            "join.row_count_changed",
            join=name,
            initial=initial,
            final=final,
            diff=final - initial,
        )
    elif how == "inner" and final > initial:
        LOGGER.warning("join.unexpected_expansion", join=name, initial=initial, final=final)

    return result


def join_driver_features(
    base: pd.DataFrame,
    driver_features: pd.DataFrame,
    *,
    on: list[str] = PK,
) -> pd.DataFrame:
    """Jointure features pilote (1:1 attendu)."""
    return _validate_join(base, driver_features, on=on, how="left", name="driver_features")


def join_constructor_features(
    base: pd.DataFrame,
    constructor_features: pd.DataFrame,
    *,
    on: list[str] = PK,
) -> pd.DataFrame:
    """Jointure features constructeur (plusieurs pilotes même constructeur → m:1)."""
    return _validate_join(
        base, constructor_features, on=on, how="left", name="constructor_features"
    )


def join_circuit_features(
    base: pd.DataFrame,
    circuit_features: pd.DataFrame,
    *,
    on: list[str] = PK,
) -> pd.DataFrame:
    """Jointure features circuit (1:1 par pilote/circuit)."""
    return _validate_join(base, circuit_features, on=on, how="left", name="circuit_features")


def join_weekend_features(
    base: pd.DataFrame,
    weekend_features: pd.DataFrame,
    *,
    on: list[str] = PK,
) -> pd.DataFrame:
    """
    Jointure features week-end (LEFT car dispo variable selon session_state).
    Les colonnes *_available indiquent si la feature est renseignée.
    """
    return _validate_join(base, weekend_features, on=on, how="left", name="weekend_features")

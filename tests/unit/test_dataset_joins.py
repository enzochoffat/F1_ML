import pandas as pd

from f1_predict.dataset.joins import join_driver_features, join_weekend_features


def test_join_driver_features_no_loss():
    base = pd.DataFrame({"season": [2024, 2024], "round": [1, 1], "driver_code": ["VER", "NOR"]})
    feats = pd.DataFrame(
        {
            "season": [2024, 2024],
            "round": [1, 1],
            "driver_code": ["VER", "NOR"],
            "driver_career_wins": [50, 5],
        }
    )
    out = join_driver_features(base, feats)
    assert len(out) == 2
    assert "driver_career_wins" in out.columns
    assert out.loc[out.driver_code == "VER", "driver_career_wins"].values[0] == 50


def test_join_driver_features_missing_driver_kept():
    base = pd.DataFrame({"season": [2024, 2024], "round": [1, 1], "driver_code": ["VER", "NOR"]})
    feats = pd.DataFrame(
        {"season": [2024], "round": [1], "driver_code": ["VER"], "driver_career_wins": [50]}
    )
    out = join_driver_features(base, feats)
    assert len(out) == 2
    assert out.loc[out.driver_code == "NOR", "driver_career_wins"].isna().all()


def test_join_weekend_features_left_join():
    base = pd.DataFrame({"season": [2024], "round": [1], "driver_code": ["VER"]})
    feats = pd.DataFrame(
        {
            "season": [2024],
            "round": [1],
            "driver_code": ["VER"],
            "fp1_best_lap": [90.5],
            "fp1_available": [True],
        }
    )
    out = join_weekend_features(base, feats)
    assert len(out) == 1
    assert bool(out.iloc[0]["fp1_available"]) is True
    assert out.iloc[0]["fp1_best_lap"] == 90.5


def test_join_weekend_features_missing_session_null():
    base = pd.DataFrame({"season": [2024], "round": [1], "driver_code": ["VER"]})
    feats = pd.DataFrame(
        {
            "season": [2024],
            "round": [1],
            "driver_code": ["VER"],
            "fp2_best_lap": [91.0],
            "fp2_available": [True],
        }
    )
    out = join_weekend_features(base, feats)
    assert len(out) == 1
    assert bool(out.iloc[0]["fp2_available"]) is True
    # fp1 columns not in right df, so they won't exist in result
    assert "fp1_best_lap" not in out.columns
    assert "fp1_available" not in out.columns

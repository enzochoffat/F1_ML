"""DATA-004 — Tests d'intégration contre l'API OpenF1 réelle.

Désactivés par défaut : définir ``F1_ENABLE_OPENF1_LIVE=1`` pour les lancer.
Les endpoints live (payants) ne sont pas appelés ici : seule la partie
historique gratuite est exercée.
"""

import os

import pytest

from f1_predict.data import DataAvailability, OpenF1Client

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("F1_ENABLE_OPENF1_LIVE") not in ("1", "true", "yes"),
        reason="tests live OpenF1 désactivés (F1_ENABLE_OPENF1_LIVE=1 pour activer)",
    ),
]


def test_live_meetings_2023() -> None:
    client = OpenF1Client.from_settings()

    meetings = client.get_meetings(2023)

    assert meetings.availability is DataAvailability.AVAILABLE
    assert meetings.n_records > 0
    assert all(m.year == 2023 for m in meetings.records)


def test_live_sessions_et_laps_singapore_2023() -> None:
    client = OpenF1Client.from_settings()
    as_of = client.get_meetings(2023)
    assert as_of.availability is DataAvailability.AVAILABLE

    meeting = client.find_meeting(2023, country_name="Singapore")
    assert meeting is not None

    sessions = client.get_sessions(2023, meeting_key=meeting.meeting_key)
    assert sessions.availability is DataAvailability.AVAILABLE
    race_keys = [
        s.session_key
        for s in sessions.records
        if s.session_name == "Race" and s.date_start is not None
    ]
    assert race_keys

    laps = client.get_laps(race_keys[0], driver_number=1)
    assert laps.availability is DataAvailability.AVAILABLE
    assert laps.n_records > 0
    assert all(lap.driver_number == 1 for lap in laps.records)

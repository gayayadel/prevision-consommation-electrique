from datetime import date

from conso_elec.calendar_fr import bridge_days, easter, french_holidays, holiday_set


def test_easter_known_dates():
    assert easter(2024) == date(2024, 3, 31)
    assert easter(2025) == date(2025, 4, 20)
    assert easter(2026) == date(2026, 4, 5)


def test_french_holidays_2025():
    h = french_holidays(2025)
    assert len(h) == 11
    assert date(2025, 5, 29) in h  # Ascension
    assert date(2025, 6, 9) in h  # Lundi de Pentecôte


def test_bridge_days():
    # Ascension 2025 = jeudi 29 mai -> pont le vendredi 30.
    assert date(2025, 5, 30) in bridge_days(holiday_set([2025]))

"""Jours fériés français, calculés sans dépendance externe."""

from __future__ import annotations

from datetime import date, timedelta


def easter(year: int) -> date:
    """Dimanche de Pâques (algorithme grégorien anonyme, dit de Meeus/Jones/Butcher)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month, day = divmod(h + l_ - 7 * m + 114, 31)
    return date(year, month, day + 1)


def french_holidays(year: int) -> dict[date, str]:
    e = easter(year)
    return {
        date(year, 1, 1): "Jour de l'an",
        e + timedelta(days=1): "Lundi de Pâques",
        date(year, 5, 1): "Fête du travail",
        date(year, 5, 8): "Victoire 1945",
        e + timedelta(days=39): "Ascension",
        e + timedelta(days=50): "Lundi de Pentecôte",
        date(year, 7, 14): "Fête nationale",
        date(year, 8, 15): "Assomption",
        date(year, 11, 1): "Toussaint",
        date(year, 11, 11): "Armistice",
        date(year, 12, 25): "Noël",
    }


def holiday_set(years) -> set[date]:
    out: set[date] = set()
    for y in years:
        out |= set(french_holidays(y))
    return out


def bridge_days(holidays: set[date]) -> set[date]:
    """« Ponts » : lundi avant un mardi férié, vendredi après un jeudi férié."""
    out = set()
    for h in holidays:
        if h.weekday() == 1:
            out.add(h - timedelta(days=1))
        elif h.weekday() == 3:
            out.add(h + timedelta(days=1))
    return out

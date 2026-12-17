"""Paramètres du projet."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

ODRE_EXPORT = (
    "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/{dataset}/exports/parquet"
    "?select=date_heure,consommation,prevision_j1"
)
# Données consolidées (historique) puis temps réel (mois en cours).
ODRE_DATASETS = ["eco2mix-national-cons-def", "eco2mix-national-tr"]

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"

# Température "nationale" = moyenne des grandes agglomérations pondérée par leur population
# (millions d'habitants, aires d'attraction INSEE arrondies). C'est l'approche classique des
# gestionnaires de réseau : la consommation de chauffage suit là où vivent les gens.
CITIES = {
    "paris": (48.85, 2.35, 13.2),
    "lyon": (45.76, 4.84, 2.3),
    "marseille": (43.30, 5.37, 1.9),
    "lille": (50.63, 3.06, 1.5),
    "toulouse": (43.60, 1.44, 1.5),
    "bordeaux": (44.84, -0.58, 1.4),
    "nantes": (47.22, -1.55, 1.0),
    "nice": (43.70, 7.27, 1.0),
    "strasbourg": (48.57, 7.75, 0.8),
    "rennes": (48.11, -1.68, 0.8),
}

START_DATE = "2015-01-01"
TIMEZONE = "Europe/Paris"

# Backtest à fenêtre croissante : chaque année est prédite par un modèle entraîné
# uniquement sur les années précédentes.
TEST_YEARS = [2024, 2025, 2026]

# Confinement strict du printemps 2020 : comportement non représentatif, exclu de l'entraînement.
EXCLUDED_PERIODS = [("2020-03-15", "2020-05-31")]

RANDOM_STATE = 42

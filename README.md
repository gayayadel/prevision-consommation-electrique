# Prévision J-1 de la consommation électrique française

![CI](https://github.com/gayayadel/prevision-consommation-electrique/actions/workflows/ci.yml/badge.svg)

Prévision **heure par heure, la veille pour le lendemain**, de la consommation d'électricité
en France métropolitaine, à partir des données publiques de RTE (éCO2mix) et de températures
historiques. Le modèle est évalué par **backtest sur près de trois ans** et comparé à la
**prévision officielle J-1 de RTE**.

| Modèle (backtest 2024 → déc. 2026, 20 505 heures) | MAPE | MAE | RMSE |
|---|---:|---:|---:|
| Naïf : même heure, semaine précédente | 6,53 % | 3 577 MW | 5 207 MW |
| Prévision officielle RTE J-1 (brute) | 2,75 % | 1 404 MW | 1 740 MW |
| Prévision officielle RTE J-1 **recalée** (biais corrigé) | 2,16 % | 1 106 MW | 1 417 MW |
| **LightGBM, température observée** | **1,96 %** | **1 039 MW** | **1 421 MW** |
| LightGBM, température bruitée (simulation d'une prévision météo) | 2,50 % | 1 328 MW | 1 815 MW |

![Semaine du pic](reports/figures/semaine_pic.png)

## Lecture honnête des résultats

- **Avec une météo parfaite, le modèle fait aussi bien que RTE** (MAPE 1,96 % contre 2,16 %,
  RMSE équivalente). Mais RTE prévoit avec une prévision météo, alors que ce backtest utilise
  la **température réellement observée**.
- **Avec une erreur météo réaliste, RTE reste meilleur.** En simulant une prévision de
  température imparfaite (biais journalier σ = 1,5 °C + bruit horaire), l'erreur du modèle
  monte à 2,50 %. **La qualité de la prévision météo est donc le facteur limitant**, ce qui
  correspond à ce que l'on sait du métier : environ 2,1 GW par degré en hiver (voir
  ci-dessous).
- **La prévision RTE brute a un biais d'environ -1 GW** par rapport à la série consolidée
  publiée ensuite (écart de périmètre entre la série prévue et la série consolidée). Pour une
  comparaison juste, la prévision RTE est recalée en lui ajoutant son biais moyen de l'année
  précédente, sans aucune information future.
- **Limite connue des arbres de décision** : sur la semaine record de janvier 2026 (figure
  ci-dessus), LightGBM sous-estime les pics, car il ne sait pas extrapoler au-delà des niveaux
  vus à l'entraînement. C'est un argument pour un modèle hybride (régression linéaire sur la
  température + boosting sur les résidus).

| Erreur par heure | Erreur par mois |
|---|---|
| ![](reports/figures/erreur_par_heure.png) | ![](reports/figures/erreur_mensuelle.png) |

## Données

| Source | Contenu | Accès |
|---|---|---|
| [RTE éCO2mix national](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/) | consommation au pas 15/30 min et prévision J-1 de RTE, 2012 → aujourd'hui | API ODRE, export Parquet |
| [Open-Meteo Archive](https://open-meteo.com/en/docs/historical-weather-api) | température horaire à 2 m | API, sans clé |

La **température nationale** est la moyenne de 10 grandes agglomérations, pondérée par leur
population : la consommation de chauffage suit l'endroit où vivent les gens.

![Thermosensibilité](reports/figures/thermosensibilite.png)

La relation est fortement non linéaire : sous ~15 °C, chaque degré de moins ajoute environ
**2,1 GW** de consommation un jour ouvré (pente estimée sur 2023-2026 ; 2,2 GW sur 2015-2019,
la baisse reflétant l'efficacité énergétique et la sobriété). Au-dessus, la climatisation
fait remonter légèrement la courbe.

**Qualité des données.** L'ingestion signale les trous de plus de 24 h. RTE n'a pas encore
publié la consommation consolidée d'**avril à octobre 2026** : l'année 2026 du backtest ne
contient donc que des mois d'hiver (janvier-mars, novembre-décembre), plus difficiles, et les
mois de novembre-décembre proviennent de la série temps réel. C'est pourquoi les scores 2026
sont moins bons et non comparables aux années complètes (détail par année dans
[`reports/metrics.json`](reports/metrics.json)).

## Méthode

### Pas de fuite d'information

La prévision du jour J est produite **la veille vers midi**. Les variables ne peuvent donc
utiliser que des consommations connues à ce moment-là, soit au moins **48 heures avant**
l'heure cible :

| Variable | Description |
|---|---|
| `lag_48h`, `lag_168h` | consommation à la même heure 2 jours et 7 jours avant |
| `moyenne_j2` | moyenne des 24 h se terminant 48 h avant |
| `temperature`, `temp_lissee_24h`, `temp_lissee_72h` | température et moyennes exponentielles (inertie thermique des bâtiments) |
| `degres_chauffage` | `max(0, 15 °C - température lissée)` |
| `heure`, `jour_semaine`, `jour_annee_sin/cos` | calendrier, en **heure locale** (le changement d'heure est géré) |
| `ferie`, `pont`, `vacances_noel`, `aout` | jours fériés français calculés (dont Pâques) et périodes creuses |
| `tendance` | temps écoulé, pour l'évolution lente de la consommation |

Un test unitaire vérifie la règle : modifier la consommation des 47 dernières heures ne
change **aucune** variable de l'heure prédite.

### Backtest à fenêtre croissante

Pour chaque année testée (2024, 2025, 2026), le modèle est réentraîné **uniquement sur les
années précédentes**, comme il le serait en production. Le confinement du printemps 2020 est
exclu de l'entraînement car non représentatif. Toutes les méthodes sont comparées sur
exactement les mêmes heures.

![Importance des variables](reports/figures/importance_variables.png)

## Lancer le projet

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
make install
make data        # télécharge consommation et températures (~1 min, mis en cache)
make backtest    # réentraîne 3 modèles, écrit reports/ (~1 min)
make test
```

Sans `make` : `python -m conso_elec.ingest` puis `python -m conso_elec.backtest`.

## Structure

```
src/conso_elec/
├── config.py        # sources, villes et poids, années de test
├── ingest.py        # RTE + Open-Meteo -> Parquet, contrôle des trous
├── calendar_fr.py   # jours fériés français (calcul de Pâques), ponts
├── features.py      # variables, garanties sans fuite
├── backtest.py      # backtest, référence RTE recalée, simulation d'erreur météo
└── report.py        # figures
tests/               # calendrier, absence de fuite, agrégation horaire, métriques
```

## Pistes d'amélioration

- Utiliser de **vraies prévisions météo archivées** (Open-Meteo *Previous Runs API*) au lieu
  d'une simulation de l'erreur.
- Ajouter la nébulosité et le rayonnement (éclairage, autoconsommation solaire).
- Modèle hybride linéaire + boosting pour mieux extrapoler les vagues de froid extrêmes.
- Intervalles de prédiction (régression quantile LightGBM).

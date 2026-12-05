# Apartment price prediction in Poland (PySpark)

Predicting the asking price of apartments in the 15 largest Polish cities with Spark MLlib, evaluated on a later month than the ones used for training. Originally a university project.

## Overview

The notebook [`house_prediction.ipynb`](house_prediction.ipynb) walks through the whole pipeline:

1. **Loading** - all monthly snapshots (August 2023 - June 2024) are combined; repeated listings are removed by `id` (the latest snapshot is kept).
2. **Time-based split** - the most recent month is the test set, all earlier months are used for training, so the model is always scored on listings that appeared *after* the ones it learned from.
3. **Cleaning and imputation** - missing building types, elevators, floors and number of floors are filled with rules based on the build year and building type; floors and build years are binned.
4. **Exploratory analysis** - price outliers, distributions, price trends over time, an interactive map, correlation heatmaps.
5. **Feature engineering** - one-hot encoding, merging highly correlated distance features, correlation-based feature selection (computed on training months only).
6. **Modelling** - Linear Regression, Random Forest and Gradient Boosted Trees (Spark MLlib), first with default parameters and then tuned with 5-fold cross-validation and grid search. Models are compared by RMSE and R² on the test month.

## Interactive map

The notebook saves a standalone map to `maps/price_map.html` (open it in a browser). Listings are aggregated into ~1 km grid cells, coloured by median price per m², with a toggle for each city.

GitHub does not run the JavaScript of HTML files, so the map is not displayed inside the repository itself. To show it, either add a screenshot to this README or publish the `maps/` folder with GitHub Pages.

## Dataset

*Apartment Prices in Poland* on Kaggle (author: Krzysztof Jamroz) - monthly snapshots of apartment sale listings from August 2023 to June 2024 (slug: `krzysztofjamroz/apartment-prices-in-poland`).

The data is **not included** in this repository. The notebook downloads it automatically with `kagglehub` (Kaggle may ask you to log in). Alternatively, put the `apartments_pl_YYYY_MM.csv` files in a `data/` folder and they will be used instead. The `apartments_rent_pl_*` files (rents) are ignored.

Check the dataset's licence on its Kaggle page before redistributing it.

## Results

Test-month scores (see the last cells of the notebook for the tuned parameters):

| Model | Baseline RMSE (PLN) | Baseline R² | Tuned RMSE (PLN) | Tuned R² |
|---|---|---|---|---|
| Linear Regression | TBD | TBD | TBD | TBD |
| Random Forest | TBD | TBD | TBD | TBD |
| Gradient Boosted Trees | TBD | TBD | TBD | TBD |

## Running it

Requirements: Python 3.10+ and a Java JDK (17 or newer), because PySpark runs on the JVM. The notebook also runs on Google Colab.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook house_prediction.ipynb
```

The hyperparameter search (3 models x 9 combinations x 5 folds) takes several minutes on the full data. Spark runs locally; no cluster is needed.

## Limitations and next steps

See section 7 of the notebook. In short: prices are asking prices, the imputation rules are heuristics, feature selection is based on simple correlation, the test score comes from a single month, location is only used through the city, and the target is not log-transformed.

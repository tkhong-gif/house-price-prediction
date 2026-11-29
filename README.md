# Let Me Have a House

A pipeline for Mecklenburg County, North Carolina property records. It loads
county parcel data, cleans it, assigns each house to an area (a town, or a
part of Charlotte), adds house, neighborhood and accessibility features, and
trains models that estimate a property's assessed value (`total_value`). The
estimate is meant as a reference number people can use when judging a market
price.

**Team:** Tam Khong, Eric Toan, Ethan Wan

- [Installation](#installation)
- [Get started: train demo models in under a minute](#get-started-train-demo-models-in-under-a-minute)
- [Full data and trained models](#full-data-and-trained-models)
- [Example code (`bin/`)](#example-code-bin)
- [Is the model reliable? (analysis)](#is-the-model-reliable-analysis)
- [Tests](#tests)
- [Contact](#contact)
- [License](#license)
- [Use of AI tools](#use-of-ai-tools)
- [Documentation of every stage and function](#srcutils)

## Installation

**Requirements:** Python 3.14 or newer, and about 1 GB of free disk space if
you download the full models.

**Required libraries** (all installed by the commands below):

| Library | Used for |
|---|---|
| `pandas`, `numpy` | loading and transforming the property tables |
| `scikit-learn` | preprocessing, random forest and gradient boosting models, metrics, nearest-neighbor lookups |
| `geopandas` | reading the Overture Maps places file (GeoParquet) |
| `overturemaps` | command-line tool that downloads the places data |
| `pyyaml` | reading `config/config.yaml` |
| `requests` | ArcGIS downloads for other counties (currently switched off) |
| `joblib` | saving and loading models (comes with scikit-learn) |
| `matplotlib`, `seaborn`, `ipykernel`, `pytest` | notebooks, figures and tests (development group, installed by `uv sync` by default) |
| `xgboost` | optional: only if XGBoost is switched back on in `training.py`. Install with `uv sync --extra xgboost` |

**Option A: with [uv](https://docs.astral.sh/uv/) (recommended).** It reads
`uv.lock` and installs the exact versions we used.

```bash
git clone https://github.com/tkhong-gif/house-price-prediction.git
cd house-price-prediction
pip install uv        # only if you don't have uv yet
uv sync
```

**Option B: with pip.**

```bash
git clone https://github.com/tkhong-gif/house-price-prediction.git
cd house-price-prediction
python -m venv .venv
# Windows:            .venv\Scripts\activate
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
```

With Option B, run the commands below with `python` instead of `uv run python`.

## Get started: train demo models in under a minute

The repository includes a small dataset, `data/sample/properties_sample.csv`:
10,000 randomly chosen houses from the full feature table (295,000 houses),
with addresses, deed references and parcel IDs removed. It needs no download.

```bash
uv run python bin/quick_train.py            # train both model types on the sample
uv run python bin/predict_example.py --demo # estimate one house with those models
```

Expected output (about 10 seconds):

```
loaded 9,998 houses from the sample
trained on 7,998 houses, tested on 2,000
                         RMSE        MAE  R squared  avg error
  random_forest        98,216     48,529      0.903       9.2%
  gradient_boosting     85,594     42,021      0.926       7.9%
saved demo models to .../output/models/demo/
Example house: 2 bed, 1 bath, 1,017 sq ft, built 1950, CHARLOTTE_1
  with_neighborhood_price random_forest: $225,286
  with_neighborhood_price gradient_boosting: $225,526
```

The demo runs the same steps as the full training (split, neighborhood price
features from training houses only, preprocessing, model on log(value)), with
fixed settings (`training.DEFAULT_PARAMS`) instead of a hyperparameter search.
The full models are more accurate (gradient boosting reaches R squared 0.967,
average error 5.1%) because they are trained on 30 times more houses and their
settings are tuned.

To run the whole demo in one command, including the reliability analysis on
the sample with 2 splits (about 2 minutes):

```bash
uv run python -m src.pipeline --sample
```

## Full data and trained models

The full feature table and trained models are too large for GitHub (no file
over 100 MB), so they are on Google Drive:

**Download: [Google Drive folder](https://drive.google.com/drive/folders/1IyK-7Sx1CYXt_PqKBSZho8eg_S3ajMOv?usp=drive_link)**

| File in the Drive folder | Size | Needed for |
|---|---|---|
| `output/models/*_preprocessor.joblib` (2 files) | under 1 MB | `predict`, `evaluating` |
| `output/models/*_gradient_boosting.joblib` (2 files, the best models) | 41 MB each | `predict`, `evaluating` |
| `output/models/*_random_forest.joblib` (2 files, optional) | about 1 GB each | comparing with the random forest |
| `data/features/properties_features.csv` | 100 MB | `evaluating`, `training`, `finetune`, `analysis` |

The preprocessors and models must come from the same training run, so download
them together.

1. Open the link and click **Download** (top right). Google zips the folder.
   For large files it shows a "can't scan for viruses" notice; click
   **Download anyway**.
2. Unzip it. It contains `output/` and `data/` folders.
3. Copy those two folders into the cloned repository, so the files end up at
   `house-price-prediction/output/models/...` and
   `house-price-prediction/data/features/properties_features.csv`. Merge with
   the existing `data/` folder if asked.
4. Check that it works:

   ```bash
   uv run python bin/predict_example.py         # full models
   uv run python bin/predict_example.py --parcel 22339119   # a real house, with its actual value
   uv run python -m src.components.evaluating   # 10 test houses, about 6% average error
   ```

The raw county file (`Cama_Table_transformed.csv`) is not shared, because it
contains owners' names and mailing addresses. It is only needed to rebuild the
pipeline from the start. It is Mecklenburg County's
[Tax Parcels with CAMA Data](https://maps.mecknc.gov/opendata/metadata/Tax_Parcels_with_CAMA_Data.html)
(downloads are named `Cama_Table.csv`), from the county's
[GIS Data Center](https://gis.mecknc.gov/data-center). The `ingest` stage
downloads it from the county's ArcGIS service
(`TaxParcel_camadata`, the `mecklenburg` entry in `config/config.yaml`) to
`data/raw/merklenburg/Cama_Table_transformed.csv`; a downloaded `Cama_Table.csv`
can also be saved there under that name. The county updates it
regularly, so a new download gives slightly different results. See
[Running each stage](#running-each-stage).

## Example code (`bin/`)

| Script | What it does |
|---|---|
| [`bin/quick_train.py`](bin/quick_train.py) | Trains a demo random forest and gradient boosting model on the sample and prints their accuracy |
| [`bin/predict_example.py`](bin/predict_example.py) | Estimates one house with every trained model: the example house in `src/components/predict.py`, or a real one with `--parcel <id>`; `--demo` uses the demo models |
| [`bin/make_sample.py`](bin/make_sample.py) | Rebuilds the sample (and the shareable full table) from the feature table |

Run them from the repository root, for example
`uv run python bin/quick_train.py`.

## Is the model reliable? (analysis)

`src/components/analysis.py` checks the model in ways one test score can't. It
writes every table to `reports/analysis/` and puts them together in
`reports/analysis/report.md`.

```bash
uv run python -m src.components.analysis --sample --splits 2   # quick check on the sample, about 2 minutes
uv run python -m src.components.analysis --splits 2            # full feature table, 25 models, a few hours
uv run python -m src.components.analysis                       # full feature table, 5 splits, 61 models, several hours
```

Results on the full feature table (294,983 houses, 5 random 80/20 splits,
mean ± standard deviation; running it writes the full report to
`reports/analysis/report.md`, which is not kept on GitHub):

| Model | MAE | Average error | R squared |
|---|---|---|---|
| Baseline: heated area × neighborhood $/sq ft | $78,565 ± 989 | 16.7% ± 0.1% | 0.82 ± 0.03 |
| `with_neighborhood_price` random forest | $30,132 ± 625 | 5.5% ± 0.0% | 0.93 ± 0.03 |
| `with_neighborhood_price` **gradient boosting** | **$28,078 ± 613** | **5.2% ± 0.0%** | **0.95 ± 0.03** |
| `without_neighborhood_price` random forest | $31,602 ± 672 | 5.7% ± 0.1% | 0.93 ± 0.03 |
| `without_neighborhood_price` gradient boosting | $28,953 ± 564 | 5.3% ± 0.0% | 0.95 ± 0.04 |

- **Better than the baseline:** the best model's MAE is 64% lower than the
  baseline's, so the features add real information beyond size × neighborhood
  price.
- **Gradient boosting beats the random forest** on every split. A random
  forest averages similar houses, which pulls estimates toward the middle;
  boosting adds corrections instead, so it handles the ends better.
- **Stable:** the average error is the same on every split (5.1–5.2%). R squared
  and RMSE vary more, because a few very expensive houses with large errors
  dominate both: on one split R squared fell to 0.89 while the average error
  stayed at 5.2%. Report average error and MAE first.
- **Where it is weakest:** the cheapest fifth of houses (6.4% average error) and
  the most expensive fifth (6.9%, 77% of houses within 10%), against about 4%
  in between; areas CHARLOTTE_7, CHARLOTTE_6 and CHARLOTTE_4 (about 7.5%);
  single-family houses (5.6%) more than condos (4.2%) and townhouses (3.0%).
- **Feature groups** (decision rule, gradient boosting without the neighborhood
  price): the house itself (+114% MAE when left out), the neighborhood price
  trend (+4.9%) and location (+2.4%) matter in all 5 splits. Education, health
  care, emergency access, activity and density each add 1% or less: once
  location is known, they add little of their own.
- **Same house, different area:** one typical house is estimated at $719,062 in
  CHARLOTTE_7 and $326,537 in CHARLOTTE_4, 2.2 times as much.

These numbers come from fixed-setting models, so they are slightly below the
tuned models from `training.py` (5.1% average error for gradient boosting).
The sample gives higher errors (about 8%), because 10,000 houses are too few to
learn as much.

## Contact

Questions about the project:

- Tam Khong: [tkhong@charlotte.edu](mailto:tkhong@charlotte.edu)
- Eric Toan: [ntoan@charlotte.edu](mailto:ntoan@charlotte.edu) or [ngdtoan58@gmail.com](mailto:ngdtoan58@gmail.com)
- Ethan Wan: [ewan@charlotte.edu](mailto:ewan@charlotte.edu)

You can also [open an issue](https://github.com/tkhong-gif/house-price-prediction/issues)
on GitHub.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

## Use of AI tools

We used Claude (Anthropic) as a coding assistant to help organize the
repository, add function comments, draft parts of this README (installation,
get started, data download and contact sections) and check for mistakes and
personal data. Claude also drafted the analysis stage (`analysis.py`), the
pipeline runner (`src/pipeline/run_pipeline.py`) and the tests, and removed
unused files and dependencies. The data pipeline, features and models are our own work. All
AI-assisted changes were reviewed and tested by the authors.

## Research question

How much of a home's assessed value in Mecklenburg County is explained by the
house itself, the area it is in, and its access to education, health care,
emergency services and activities, and how does the value of the same house
differ between areas?

## What the data is

The data comes from the Mecklenburg County tax assessor. Each row is one
parcel as the county has it on file today. It is not a sales history and not a
listing feed.

Each row contains:

- the property as it is now: heated area, bedrooms, bathrooms, year built,
  lot size, location
- the county's assessed value (`total_value`, and its land and building parts),
  from the 2023 countywide revaluation
- only the most recent recorded sale (`sale_price`, `sale_date`). Many rows
  have no usable sale.

The data does not contain:

- houses currently for sale or their asking prices
- earlier sales of the same house
- the condition of the house at the time it sold
- the type of sale (market sale, family transfer, foreclosure, and so on)

What this means:

- The models estimate the 2023 assessed value, not today's market price.
  Whether to adjust estimates to today's prices is an open question.
- `arms_length_sale` is an estimate, because the data does not record the
  type of sale.
- Nothing in this project can find a house that is for sale now. That would
  need a source of active listings.

Places (schools, clinics, parks, fire stations and so on) come from Overture
Maps. Its categories are noisy, which is handled in `feature_engineering.py`
as described below.

## Status

| Stage | File | Status |
|---|---|---|
| Config loading | `src/utils/load_config.py` | Implemented |
| Shared helpers | `src/utils/common.py` | Implemented |
| 1. Ingest raw data | `src/components/data_ingestor.py` | Implemented. Already run once; only needed to rebuild from scratch |
| 2. Clean and assign areas | `src/components/data_preprocessing.py` | Implemented |
| 3. Feature engineering | `src/components/feature_engineering.py` | Implemented. School quality not yet added. |
| 4. Training | `src/components/training.py` | Implemented |
| 5. Evaluation | `src/components/evaluating.py` | 10-house validation implemented. Baseline, repeated splits and feature-group tests are in `analysis.py` |
| 5b. Retrain best model | `src/components/finetune.py` | Implemented |
| 6. Prediction | `src/components/predict.py` | Implemented |
| 7. Reliability and feature-group analysis | `src/components/analysis.py` | Implemented |
| Pipeline orchestration | `src/pipeline/run_pipeline.py` | Implemented |
| Tests | `test/` | Implemented (`uv run pytest`), run on every push by GitHub Actions |

## Current models

Two model types are in use (`training.MODEL_TYPES`): random forest and
gradient boosting (scikit-learn's `HistGradientBoostingRegressor`). All 4
models (2 feature sets × 2 model types) come from one full training run with
every current feature and tuned settings
([`reports/training_metrics.csv`](reports/training_metrics.csv)). Test set:
about 59,000 houses the models never saw.

| Model in `output/models/` | RMSE | MAE | R squared | Average error |
|---|---|---|---|---|
| `with_neighborhood_price_gradient_boosting` (**best, the default**) | $65,114 | $27,309 | 0.967 | 5.08% |
| `without_neighborhood_price_gradient_boosting` | $65,975 | $27,998 | 0.966 | 5.21% |
| `with_neighborhood_price_random_forest` | $74,603 | $29,611 | 0.957 | 5.51% |
| `without_neighborhood_price_random_forest` | $75,908 | $31,257 | 0.955 | 5.81% |

The tuned gradient boosting settings
([`reports/best_hyperparameters.json`](reports/best_hyperparameters.json)) are
learning rate 0.03, 127 leaves per tree, at least 10 houses per leaf and half
of the features per split, with the number of trees set by early stopping. A
gradient boosting file is 41 MB, against about 1 GB for a random forest.

`predict.py` uses whichever model scored best in `training_metrics.csv`, so
gradient boosting is the default with no code change. XGBoost is switched off;
gradient boosting is the same method without the extra dependency.

## Data flow

```
data_ingestor.py
  Overture Maps places     -> data/raw/NC parquet/nc_places.parquet
  Mecklenburg CAMA (county ArcGIS) -> data/raw/merklenburg/Cama_Table_transformed.csv
        |
        v
data_preprocessing.py
  nc_places_map()                   -> data/processed/nc_places_map.csv
  merge_all_counties()
    -> clean_properties()
    -> assign_area()                -> data/processed/properties_clean.csv
        |
        v
feature_engineering.py
  build_features()                  -> data/features/properties_features.csv
        |
        v
training.py
  2 feature sets x 2 model types    -> output/models/*.joblib
  metrics                           -> reports/training_metrics.csv,
                                       reports/best_hyperparameters.json
        |
        v
predict.py                          (loads the saved models)

analysis.py                         (trains its own fixed-setting forests)
  baseline, repeated splits,
  error breakdowns, feature groups  -> reports/analysis/report.md
```

## Setup

See [Installation](#installation). `overturemaps` is used as a command-line tool
(called through `subprocess`), not as a Python import.

## Running each stage

Run every stage in order with the pipeline runner, from the repository root:

```bash
uv run python -m src.pipeline                  # ingest -> preprocess -> features -> train -> evaluate -> analyze
uv run python -m src.pipeline --from train     # resume from a stage
uv run python -m src.pipeline --only analyze   # one or more stages (comma-separated); finetune runs only this way
uv run python -m src.pipeline --sample         # the no-download demo
```

The runner checks every stage's input files before starting, so a missing
download fails immediately with a hint instead of halfway through training.

Or run each stage on its own:

```bash
uv run python -m src.components.data_ingestor        # download places data (skipped if already downloaded)
uv run python -m src.components.data_preprocessing   # clean and assign areas
uv run python -m src.components.feature_engineering  # add features
uv run python -m src.components.training             # train models
uv run python -m src.components.evaluating           # validate 10 houses
uv run python -m src.components.finetune             # retrain the best model on current features
uv run python -m src.components.predict              # example estimates
uv run python -m src.components.analysis             # reliability and feature-group analysis
```

Each stage reads its inputs from the previous stage's output files, so they
must be run in order the first time. Preprocessing and feature engineering
each take about 20 seconds. Training takes much longer, because it runs a
hyperparameter search for 4 models on about 295,000 houses.
`finetune.py`, which retrains one model with known settings, takes about a
minute.

## Troubleshooting

- **`ModuleNotFoundError: No module named 'src'`**: the file was run directly
  (for example with the IDE's run button, or `python src/components/x.py`).
  Run it as a module from the repository root instead:
  `uv run python -m src.components.x`.
- **`FileNotFoundError` for `nc_places.parquet`**: the places data hasn't been
  downloaded yet. Run `data_ingestor` before `data_preprocessing`.
- **`No data found for release ... in query bbox`**: Overture's catalog can lag
  behind a new release. The ingestor passes `--no-stac` so it reads the full
  dataset directly instead. If the file is still missing, run the download by
  hand:

  ```bash
  uv run overturemaps download --type=place --bbox=-81.5,34.8,-80.1,36.0 -f geoparquet -o "data/raw/NC parquet/nc_places.parquet" --no-stac
  ```

- **`ParserError: Expected N fields` when loading the Mecklenburg CSV**: the
  file was re-saved by Excel with a European regional setting (`;` between
  columns, `,` as the decimal mark). `load_mecklenburg` detects this format
  from the header and reads it correctly, so this should only happen with an
  older copy of the code.
- **`VIRTUAL_ENV ... does not match the project environment` warning**: this
  is harmless with `uv run`. When running from an IDE, select
  `.venv\Scripts\python.exe` (Windows) or `.venv/bin/python` as the
  interpreter.
- **Training seems slow or stuck**: training prints nothing until it finishes,
  and models are only saved at the end. Check that the Python worker
  processes are using CPU (Task Manager on Windows, `top` on macOS/Linux).
  Keep the computer plugged in and turn off sleep, since sleeping pauses the
  run. `evaluating` and `predict` both need the trained
  models, so run them only after training has printed its metrics table.

## Configuration

All paths and settings live in `config/config.yaml`:

- `paths`: directories for raw data, processed data, features, reports and
  models. All are relative to the project root.
- `mecklenburg`: the county's ArcGIS service for the CAMA parcel table, which
  the `ingest` stage downloads, and how many rows to request at a time.
- `sources` (commented out), `params`: ArcGIS download settings for the other
  counties (Guilford, Buncombe). Not used while the project is
  Mecklenburg-only. Removing the `# ` from the `sources` block turns them back
  on.
- `nc_places`: the bounding box used to download Overture Maps places. It
  covers North Carolina and the northern part of South Carolina, so houses
  near the state line see places on both sides.
- `training`: target column, test split size, random seed, and the number of
  hyperparameter search iterations and cross-validation folds.

---

## src/utils

### `load_config.py`

`load_config()` reads `config/config.yaml` and returns it as a dictionary.
It overwrites `paths.root` with the absolute path of the project root,
found from the location of this file (two directories up). This means the
code works no matter which directory it is run from, and every other path in
the config can be written relative to the root.

### `common.py`

Small helpers used by every stage:

- `resolve_path(cfg, key)`: joins the project root with one of the configured
  paths, for example `resolve_path(cfg, "raw_data")`.
- `save_dataframe(df, path, filename)`: writes a DataFrame to CSV without the
  index, creates the folder if needed, and prints the row count.
- `read_dataframe(path, filename, **kwargs)`: reads a CSV with
  `low_memory=False` (avoids mixed-type column warnings). Extra arguments are
  passed to `pd.read_csv`.

---

## src/components

### `data_ingestor.py`

Downloads raw data. Contains one class, `data_ingestor`.

**When it is needed.** Only once, when building the project from scratch. It has
already been run, and its output (`data/raw/NC parquet/nc_places.parquet`) is
what the accessibility features were built from. No other module imports it,
and running it again does nothing if the file is already there. It is not
needed for the get-started demo, `predict` or `evaluating`, because the sample
and the shared feature table already include the places-based features.

What is currently switched off:

- The ArcGIS downloads for other counties (`ingest()` and `_fetch_all()`),
  because the project is Mecklenburg-only. They run again if the `sources`
  block in `config/config.yaml` is uncommented.

- `fetch_mecklenburg(path, source_cfg)`: downloads the county's CAMA parcel
  table from its ArcGIS service (`mecklenburg` in the config, about 450,000
  parcels, 2,000 per request, a few minutes) and saves it as
  `data/raw/merklenburg/Cama_Table_transformed.csv` with the county's column
  names. Sale dates arrive as epoch milliseconds and are written as ISO dates.
  The county's server refuses requests without a browser-like `User-Agent`, so
  one is sent. If the file already exists, the download is skipped. The file
  contains owner names and mailing addresses, so it is never shared.
- `fetch_places(path, bbox)`: runs `overturemaps download --type=place` for the
  configured bounding box and saves the result as GeoParquet. If the file
  already exists, the download is skipped.
- `ingest()`: downloads the county table with `fetch_mecklenburg` and the
  places file with `fetch_places`, then each ArcGIS source listed under
  `sources` in the config. The sources are commented out while the project is
  Mecklenburg-only.
- `_fetch_all(source)`: requests an ArcGIS source page by page, using
  `resultOffset` and `resultRecordCount`, until a page comes back smaller than
  the page size, and combines the pages into one response.

A copy of the county file can also be placed at
`data/raw/merklenburg/Cama_Table_transformed.csv` by hand (for example the
county's `Cama_Table.csv` download, renamed). `data_preprocessing` reads sale
dates in all three formats seen so far (`SALE_DATE_FORMATS`): an Excel re-save
(`25/05/22 0:00`), the county's CSV download (`5/25/2022 0:00:00.000`) and ISO
dates from `fetch_mecklenburg`.

### `data_preprocessing.py`

Loads the Mecklenburg records, maps them to a shared schema, cleans them and
assigns each house to an area.

The loaders and mappers for Buncombe, Guilford and Wake are commented out, not
deleted, so the project can go back to several counties later.

**Shared schema.** `COMMON_COLUMNS` lists the columns the data is mapped onto:
county, parcel ID, owner name, address parts, sale price and date, deed book
and page, land / building / total value, acreage, land use class,
neighborhood code, year built, heated area, bedrooms, bathrooms, latitude and
longitude.

**Loading.** `load_mecklenburg` reads the county CSV. `meck_to_common` renames
its columns to the shared schema:

- Owner name is built from last and first name.
- Bathrooms are full baths plus 0.5 per half bath.
- The source has x and y swapped, so `xcoord` is used as latitude and `ycoord`
  as longitude.
- Situs ZIP is not available.

**Places.** `nc_places_map(path, cfg)` reads the Overture places parquet and
writes `data/processed/nc_places_map.csv` with four columns: `lat`, `lon`,
`name` (primary name) and `cat` (primary category).

**Cleaning.** `clean_properties(df)` does the following, in order:

1. Drops exact duplicate rows.
2. Converts the columns in `NUMERIC_COLUMNS` to numbers.
3. Sets `sale_date` to missing if the year is before 1900 or after the
   current year.
4. Sets `sale_price` to missing when it is 0, or when it is an outlier.
   `sale_price_outlier_mask` finds outliers with the 1.5 x IQR rule on
   `log(1 + price)`, because house prices are right-skewed.
5. Sets `year_built` to missing when it is 0 (the placeholder for unknown) or
   in the future.
6. Adds `arms_length_sale`: true when the sale price is between $10,000 and
   $20,000,000 and the sale was within the last 10 years. This is a rough
   filter for normal market sales.
7. Maps `land_use_class` to `single_family`, `condo`, `townhouse`,
   `vacant_land` or `other` using `LAND_USE_MAP`, then keeps only
   `single_family`, `condo` and `townhouse`.
8. Removes rows with heated area outside 300 to 10,000 sq ft. Rows with
   missing heated area are kept.
9. Removes rows whose owner name contains a business or institution keyword
   (LLC, TRUST, BANK, CHURCH, CITY OF, and others in
   `NON_INDIVIDUAL_OWNER_KEYWORDS`). Blank owner names are kept.
10. Drops `owner_name` and `situs_zip`.

**Areas.** `assign_area(df)` adds an `area` column, used to compare the same
house across different parts of the county:

- Each house starts with its town from `situs_city`.
- `UNINC` (unincorporated land between towns) and `STALLINGS` (52 parcels of
  a town that is mostly in Union County) are not used as areas. Each of their
  parcels takes the most common town among its 15 nearest parcels
  (`nearest_label`).
- Charlotte holds about 75% of the houses, so it is split into areas made of
  whole neighborhoods (`neighborhood_code`). `median_split` keeps cutting a
  group of neighborhoods in half by house count, across its longer side, until
  each group has at most 30,000 houses. Groups are named `CHARLOTTE_1` to
  `CHARLOTTE_12`, numbered from north to south.
- Charlotte houses without a neighborhood code take the area of their nearest
  neighbors.
- The other towns keep their natural size.

Resulting areas:

| Area | Houses |
|---|---|
| `CHARLOTTE_1` to `CHARLOTTE_12` | 14,755 to 29,985 each |
| Huntersville | 19,765 |
| Mint Hill | 11,252 |
| Matthews | 8,689 |
| Cornelius | 8,408 |
| Davidson | 4,343 |
| Pineville | 2,796 |

`run()` writes the places map, loads, cleans, assigns areas, and saves
`data/processed/properties_clean.csv`.

### `feature_engineering.py`

Reads `properties_clean.csv` and `nc_places_map.csv`, adds features, and saves
`data/features/properties_features.csv`.

**House and neighborhood features**

- `add_property_age`: current year minus year built.
- `add_price_per_sqft`: sale price divided by heated area. Only filled for
  arms-length sales with heated area above 0; missing otherwise.
- `add_neighborhood_aggregates(df, source=None)`: for each
  `(county, neighborhood_code)` group, the median price per sq ft and the
  number of sales with a price per sq ft. The values are computed from
  `source` rows, which defaults to `df` itself. The feature file uses all
  rows, and `training.py` recomputes them from training rows only.
- `add_price_momentum(df, source=None)`: adds `price_momentum`, described
  below. Computed from `source` rows in the same way.

**Price momentum.** `price_momentum` is how fast prices per sq ft were rising
in the house's neighborhood before the assessment: the yearly growth rate
from 2020 through 2022. It is a measure of what buyers expected, as far as
recorded sales can show it.

- **How it is measured.** For each neighborhood, a trend line is fitted
  through the logarithm of price per sq ft of its arms-length sales against
  sale date (`_growth_by`). The slope is turned into a yearly growth rate,
  for example 0.19 for +19% a year.
- **Neighborhood first, area as fallback.** A neighborhood needs at least 30
  sales in the window (`MIN_MOMENTUM_SALES`) for its own trend. That is true
  for 446 neighborhoods, covering about 46% of houses. Other houses use their
  area's trend. Measured by area only, the feature would take just 18 values,
  which the model could already learn from `area` itself.
- **Why 2020 to 2022.** The target is the January 1, 2023 assessment, so the
  window stops there (`MOMENTUM_START`, `MOMENTUM_END`). The feature carries
  nothing from after the target date.
- **What the values look like.** The median is +19.5% a year, matching the
  roughly 40 to 50% price rise across the county in those years. Cheaper
  areas rose faster than expensive ones (CHARLOTTE_7, the most expensive
  area, has a median of +13%), so momentum is slightly negatively correlated
  with value (-0.13).
- **Limitation.** Each house carries only its most recent sale, so a
  neighborhood's sales in different years are different houses. The trend
  partly reflects which houses happened to sell, not only price change. This
  is the likely reason for a few extreme values (-29% and +74% a year), for
  example neighborhoods where new construction started selling partway
  through the window.

**Accessibility features.** Four groups, each measured in the way that fits
how people use that kind of place:

| Group | Column | Meaning |
|---|---|---|
| Education | `education_nearest_miles` | Distance to the nearest school |
| Health care | `health_care_share` | Share of places within 5 miles that are health care |
| Emergency | `emergency_fire_miles` | Distance to the nearest fire station |
| | `emergency_police_miles` | Distance to the nearest police station |
| | `emergency_medical_miles` | Distance to the nearest emergency department |
| Activity | `activity_share` | Share of places within 5 miles that are activities |
| (control) | `places_count` | Number of places of any kind within 5 miles |

The choices behind these:

- **Distance or count.** Emergency help comes from the closest station, so
  emergency uses distance to the nearest one. For health care and activity,
  having many options nearby matters, so they use places within 5 miles
  (`COUNT_RADIUS_MILES`). A larger radius, such as 20 miles, covers most of
  the county for every house and stops telling houses apart.
- **Shares, not raw counts.** Raw counts of health care and activity places
  had a correlation of 0.91, because both mostly measured how built-up the
  area is. Now `places_count` holds that on its own, and the two shares say
  what kind of places are nearby (correlation -0.27 between them). All seven
  accessibility features have correlations of 0.5 or less with each other.
- **Raw miles, not decay scores.** Tree models split on thresholds, so a
  score such as `exp(-distance / tau)` gives them exactly the same options as
  the distance itself. Raw miles are easier to explain.
- **Distance cap.** Distances are capped at 20 miles
  (`MAX_DISTANCE_MILES`). In practice no house is more than about 8.2 miles
  from the nearest place in any group.
- **Emergency departments are found by name.** Overture's
  `emergency_department` category is mostly individual ER doctors, and real
  emergency departments are filed under many other categories (for example
  `obstetrics_and_gynecology`, `travel_service`, `outpatient_care_facility`,
  or none). `label_emergency_departments` marks a place as a real emergency
  department if its name looks like one (`ED_NAME_PATTERN`, such as
  "Emergency Department", "Emergency Room", or a name ending in ER or ED), or
  if it is on a hand-checked list of acute-care hospitals whose names do not
  say so (`ED_HOSPITAL_NAMES`). This finds 34 emergency departments and
  hospitals in and around Mecklenburg.
- **Hospitals.** A hospital with an emergency department counts as emergency.
  Every other place in the `hospital` category counts as health care.
- **Ambulances are not included.** Medic, the county ambulance service, moves
  ambulances between posts during the day, and Overture's
  `ambulance_or_ems_service` places are mostly clinicians and businesses. Fire
  stations are the better measure of emergency response, since fire crews
  are also sent to medical calls.
- **Education is distance only for now.** School quality should come first
  and distance second. Adding it needs CMS attendance zone boundaries (to know
  which school each house is assigned to) and NC School Report Card grades,
  for the school year that matches the 2023 assessment.

Helper functions:

- `nearest_distance`: nearest-place search with a `BallTree` using haversine
  distance, converted to miles.
- `nearest_place_miles`: capped distance to the nearest place in a list of
  categories.
- `places_within_miles`: number of places within a radius, for a list of
  categories or for all places.
- `add_accessibility`: builds all accessibility columns.

Houses without coordinates get missing values, not guessed ones. All
Mecklenburg houses currently have coordinates.

`build_features(df, places)` runs all of the above in order.

### `training.py`

Trains models that estimate `total_value` (the 2023 assessed value).

**Two feature sets:**

| Feature set | What it is for |
|---|---|
| `with_neighborhood_price` | The best estimate. Includes `neighborhood_median_price_per_sqft`. |
| `without_neighborhood_price` | The same features without that column. The neighborhood price already contains most of the effect of location, amenities and area, so this is the model to read when asking what `area` and the accessibility features are worth. |

Each set is trained with every model type in `MODEL_TYPES`, so 4 models are
trained:

| Model type | What it is |
|---|---|
| `random_forest` | Many deep trees trained independently, and their estimates averaged |
| `gradient_boosting` | Many small trees trained one after another, each correcting the errors left by the ones before (`HistGradientBoostingRegressor`) |

`build_search_estimators` also defines XGBoost, which is the same method as
gradient boosting. It comes back by adding `"xgboost"` to `MODEL_TYPES` and
installing it with `uv sync --extra xgboost`.

**Features** (`FEATURE_COLUMNS`):

- categorical: `land_use_class`, `area`
- house: acreage, year built, heated area, bedrooms, bathrooms, property age
- location: latitude, longitude
- neighborhood: median price per sq ft, sale count, price momentum
- accessibility: the seven columns from `feature_engineering.py`

Land and building value are left out because `total_value` is their sum.
`neighborhood_code` is left out because its aggregates and `area` are
included.

**Split.** The data is split randomly: 80% for training, 20% for testing. It
is not split by neighborhood. The use case is valuing a house in a
neighborhood that already has sales. With a neighborhood-based split, every
test house would lack its neighborhood aggregates. All features built from
sale prices (`SALE_DERIVED_FEATURES`: the neighborhood aggregates and
`price_momentum`) are recomputed from training rows only
(`split_with_aggregates`), so a test house's own sale never feeds its own
features. About 8.5% of test houses are in neighborhoods with no training
sales. Their neighborhood price is filled with the median.

**Steps:**

- `load_training_data`: keeps rows with a positive target and drops the
  sale-derived features stored in the feature file.
- `split_with_aggregates`: splits the data and recomputes the sale-derived
  features.
- `build_preprocessor(features)`: numeric columns are filled with the median
  and standardized; categorical columns are filled with the most common value
  and one-hot encoded. One preprocessor is fitted per feature set.
- `build_search_estimators`: wraps each model in `RandomizedSearchCV`, which
  tries `search_iter` random hyperparameter combinations with `cv_folds`
  cross-validation folds and picks the one with the lowest RMSE. Random forest
  depth is capped to keep model files a reasonable size. Gradient boosting
  stops adding trees by itself (early stopping on 10% of the training rows,
  `GRADIENT_BOOSTING_BASE`), so its number of trees is not searched; its grid
  (`GRADIENT_BOOSTING_PARAM_DISTRIBUTIONS`) is centred on the best settings
  from a 30-candidate search on the sample. The XGBoost grid makes sure every
  combination has enough trees for its learning rate (0.01 × 100 trees barely
  learns anything: 20.9% average error on the sample). XGBoost uses
  `tree_method="approx"` and `n_jobs=1` because other settings crashed on this
  Python / XGBoost / macOS combination. Parallelism is set on the search
  instead.
- `train_models`: for each feature set, fits the preprocessor on the training
  rows, trains on `log(1 + total_value)`, converts predictions back to
  dollars, and records RMSE, MAE, R squared and MAPE on the test set.
- `make_model(model_name, params)`: a model with fixed settings
  (`DEFAULT_PARAMS`), for `bin/quick_train.py` and `analysis.py`, which skip
  the search.
- `run()` saves:
  - `output/models/<feature_set>_preprocessor.joblib`
  - `output/models/<feature_set>_<model>.joblib`
  - `reports/training_metrics.csv`
  - `reports/best_hyperparameters.json`

Each full random forest file is about 1 GB, so loading one takes a few
seconds. Gradient boosting files are much smaller (41 MB for a full model).
A full training run took about 2¼ hours on an 8-thread laptop; it prints
nothing until it finishes and saves the models only at the end.

### `evaluating.py`

**10-house validation (implemented).** A spot check that shows each model's
error house by house, instead of only as averages.

- `validate_houses(n=10, parcel_ids=None, random_state=0)`:
  - Rebuilds the test split from `training.py`, with the same settings, so
    the houses were not used to train any model. Their neighborhood
    aggregates are computed from training rows only, as in training.
  - Takes 10 random test houses, or the houses given in `parcel_ids`. A
    parcel ID that is not in the test split raises `ValueError`, because a
    house the models were trained on would give a misleadingly good result.
  - Estimates each house with every model in use (each feature set x each
    type in `MODEL_TYPES`) and adds each estimate's percent error against the
    actual `total_value`.
- `summarize(results)`: the mean and worst absolute percent error for each
  model, best first.
- The steps are also available on their own, and `finetune.py` reuses them:
  `load_splits` (the training split), `select_houses`, `add_estimates` (one
  model's estimates and errors) and `print_validation`.
- `run()` prints both tables and saves the full results, including house
  details, sale price and every estimate, to `reports/validation_houses.csv`.

The rebuilt test split only matches the one used in training if
`properties_features.csv` has not changed since the models were trained. After
rerunning feature engineering, retrain before validating.

Ten houses show how the models behave on individual cases. They are too few to
compare models; use `reports/training_metrics.csv` for that.

The baseline, repeated splits, drop-column test, noise column and same-house
comparison are in `analysis.py` (below).

### `analysis.py`

Trains its own models with fixed settings (`training.DEFAULT_PARAMS`), so it
needs only the feature table (or the sample with `--sample`), not the trained
models. Every model type is scored on both feature sets. The error breakdowns
use `BEST_MODEL` (gradient boosting with the neighborhood price), and the
feature-group tests and same-house comparison use `GROUP_MODEL` (gradient
boosting) on the `without_neighborhood_price` feature set.

- `baseline_predict`: heated area × neighborhood median price per sq ft,
  scaled by one factor fitted on the training rows (sale prices are mostly
  older and lower than the 2023 assessment). A missing neighborhood price uses
  the area's median.
- `repeated_splits`: scores the baseline, both feature sets and the
  drop-column models on `--splits` random 80/20 splits (default 5). Split 0 is
  the split `training.py` uses. Sale-derived features are recomputed from each
  split's training rows.
- `error_table`: MAE, average error, median error and the share of houses
  within 10%, by area, price band (fifths of assessed value) and land use.
- **Feature groups** (`FEATURE_GROUPS`, on the `without_neighborhood_price`
  feature set): house, location, neighborhood trend, education, health care,
  emergency, activity and density.
  - `drop_column_results`: how much test MAE rises when the group is left
    out, per split.
  - `group_importance`: a model trained with an extra column of random
    numbers (`noise`). Each group's columns are shuffled together on 5,000
    test houses, and the rise in MAE is its importance.
  - `verdicts`: the decision rule, fixed before looking at results. A group
    matters if dropping it raises MAE by at least 1%
    (`MATTERS_MIN_MAE_INCREASE`) in more than half of the splits, and
    shuffling it hurts more than shuffling the noise column.
  - Groups that carry overlapping information (location and accessibility)
    can each look small when dropped alone, because the others make up for
    it.
- `same_house_by_area`: one typical single-family house (training medians of
  size, rooms, age and lot), estimated with each area's median location and
  accessibility values.
- `--skip-drop-column` skips the feature-group tests, and `--splits` sets the
  number of splits, for faster runs.

### `finetune.py`

Retrains the last training run's best model on the current features, then
validates it. Use it after adding a feature, instead of a full training run.

- **Which model.** `best_previous_model` reads `reports/training_metrics.csv`
  from the last full training run, picks the feature set and model type in
  use with the lowest RMSE (the measure the
  hyperparameter search optimizes), and reads the settings the search chose
  for it from `reports/best_hyperparameters.json`.
- **Retraining.** The model is trained again from scratch with those settings,
  on the same training split as `training.py`, with every current feature.
  The hyperparameter search is skipped, which makes this much faster than a
  full run. Tree models cannot be updated in place when the feature list
  changes, so this is a full retrain of one model, not incremental training.
  A single random forest uses all CPU cores (`build_model`).
- **Validation against the last run.**
  - Test-set RMSE, MAE, R squared and MAPE, side by side with the last run's
    values for the same model, and the change.
  - The same houses as the last 10-house check
    (`reports/validation_houses.csv`), with the last run's estimate and the
    new one side by side. If that file does not exist, 10 random test houses
    are used.
- **Output.** Nothing from the last run is overwritten:
  - `output/models/finetuned/<feature_set>_preprocessor.joblib` and
    `<feature_set>_<model>.joblib`
  - `reports/finetuned_metrics.csv`
  - `reports/finetuned_validation_houses.csv`
- **Using the result.** `predict.py` loads the models in `output/models/`.
  To switch it to the retrained model, move its two files from
  `output/models/finetuned/` up into `output/models/`. This replaces the
  feature set's shared preprocessor, so any other model type trained on that
  feature set stops fitting it.
- **Comparing again.** The "last run" numbers always come from the last full
  training run's files, so running `finetune.py` twice compares against the
  same baseline.
- **Limitation.** The settings were chosen before the new features existed,
  so they may no longer be the best ones. A full training run tunes them
  again.

### `predict.py`

Estimates `total_value` for one house.

- `predict_total_value(features, feature_set="with_neighborhood_price", model_name=None)`:
  `features` is a dictionary of feature names to values. It returns the
  estimate in dollars.
- Any feature not given is filled the same way as in training (median or most
  common value). For the location features (`area`, latitude, longitude and
  the accessibility columns), that means a typical value for the whole county,
  so estimates are much less accurate without them.
- `feature_set` chooses between the two trained feature sets.
  `with_neighborhood_price` is the default, because it is the one meant for
  estimates. An unknown name raises `ValueError`.
- `model_name` must be a type in `training.MODEL_TYPES` (`random_forest` or
  `gradient_boosting`); anything else raises `ValueError`. Left as `None`, it is
  chosen by `best_model_name`: the trained model with the lowest test RMSE in
  `reports/training_metrics.csv`, or, without that file, gradient boosting if
  it is trained and the random forest otherwise.
- `load_model(feature_set, model_name)` returns the preprocessor and model.
  `load_artifact` caches loaded files, so repeated calls do not reload from
  disk.

---

## src/pipeline

`run_pipeline.py` runs the stages in order (`python -m src.pipeline`, see
[Running each stage](#running-each-stage)).

- `STAGES`: each stage's function, its input files and a hint for when they
  are missing. `finetune` is not in the default order (`DEFAULT_STAGES`);
  it is only useful after adding a feature.
- `select_stages`: the stages for `--from` / `--only`.
- `run`: checks every stage's inputs before the first stage starts (skipping
  inputs an earlier stage in the same run will write), then runs each stage
  and prints its duration.
- `run_sample`: the `--sample` demo: `quick_train`, one estimate, and the
  analysis on the sample.

## Tests

```bash
uv run pytest
```

The tests use small hand-made tables and the sample, so they need no download
and take about 10 seconds. GitHub Actions runs them, plus the get-started demo,
on every push (`.github/workflows/tests.yml`).

| File | Covers |
|---|---|
| `test/test_preprocessing.py` | land-use mapping, outlier mask, owner filter, cleaning rules, `median_split`, `assign_area` |
| `test/test_features.py` | distances, place counts, emergency-department labelling, price per sq ft, neighborhood aggregates, price momentum |
| `test/test_models.py` | the split recomputes aggregates from training rows only, preprocessing with missing values, model vs baseline, save/load/predict round trip, analysis tables, pipeline stage selection |

## Known issues

- The models estimate the 2023 assessed value, which can differ from today's
  market price.
- The owner-name filter removes names containing "TRUST". Many ordinary
  homeowners hold their house in a family trust, so this likely removes more
  expensive homes than cheap ones.
- `arms_length_sale` is only a price and date range check.
- Overture places data is incomplete. For example, it has no point named for
  the Novant Huntersville and Mint Hill hospitals, so `ED_HOSPITAL_NAMES` uses
  another building on each campus instead. A hospital with no point anywhere on
  its campus cannot be added this way.
- Overture categories are noisy beyond hospitals. For example, some
  `hospital` places are individual doctors or insurance companies. These add a
  little noise to `health_care_share`.
- School quality is not yet included.
- `price_momentum` is partly affected by which houses happened to sell in
  each year (see `feature_engineering.py`).
- Four towns (Matthews, Cornelius, Davidson, Pineville) have fewer than 10,000
  houses, so results for them are less reliable than for the other areas.
- The target is the county's assessed value, which can lag the market. For
  example, parcel 19516125 (Mint Hill) was assessed at $284,600, the model
  estimates $302,734, and it sold for $323,000 in July 2023.
- Parks are counted inside `activity_share` (the share of parks, gyms,
  museums and similar places within 5 miles), not as a distance of their own,
  so the analysis does not test parks separately.
- Parcel IDs are stored as the county's `parcelid`, which has no leading
  zeros (`733316`). The county's own lookup uses 8 digits (`00733316`), so pad
  with zeros when checking a parcel there.
- `property_age` and the 10-year window for `arms_length_sale` are measured
  from the current year, so rebuilding the features in a later year shifts
  them, while the target stays the 2023 assessment. Retrain after rebuilding.

## Repository layout

```
bin/              example scripts: quick demo training and prediction
src/components/   pipeline stages, including analysis.py
src/utils/        config loading and CSV helpers
src/pipeline/     run_pipeline.py: runs the stages in order
config/           config.yaml
data/raw/         downloaded and hand-placed source files
data/processed/   cleaned properties and places map
data/features/    feature table used for training
data/sample/      10,000-house sample for the get-started demo (in the repo)
notebooks/        exploration notebooks
output/models/    trained preprocessors and models (finetuned/ holds retrained ones, demo/ the quick_train.py model)
reports/          training metrics, chosen hyperparameters, house validation, analysis/
test/             pytest tests (uv run pytest)
.github/          GitHub Actions workflow that runs the tests
```

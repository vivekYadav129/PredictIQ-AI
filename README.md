# PredictIQ AI

A local-first, educational remaining useful life (RUL) analytics system for NASA C-MAPSS simulated turbofan engines. This is an attributed extension of [Ajaz Hussain Siddiqui's cmapss-rul-mlops](https://github.com/ajazhussainsiddiqui/cmapss-rul-mlops). Original MIT license is retained in LICENSE; the original README is preserved in UPSTREAM_README.md.

**Not for actual aircraft operations, maintenance decisions or airworthiness certification.** Risk bands are illustrative and do not represent validated probabilities.

## Public portfolio demo

**[Open the live PredictIQ AI demo](https://predictiq-vivek.streamlit.app).** Choose a model, load sample sensor readings, and generate a prediction. XGBoost inference and the RUL chart were verified on the hosted app on 28 December 2026.

The [cloud deployment guide](cloud_demo/README.md) explains how to publish the independently trained models and deploy the Streamlit Community Cloud app using `cloud_demo/app.py` (Python 3.11). This mode runs inference in-process and keeps visitor histories in their own sessions; the full FastAPI and database implementation remains available locally.

## What changed in this extension

- CPU-first training using consistent package imports and explicit model/dataset arguments; Ridge, XGBoost, LightGBM, RandomForest.
- Grouped CV by engine; tune on training groups only, evaluate on the official test set after fitting. Train target cap is 125 cycles; reported test errors use uncapped actual RUL. No hidden three-cycle prediction correction and no promotion based on repeated test-set comparisons.
- Save independently trained models under a separate `PredictIQ ...` name and log metrics, model and evaluation artifacts to MLflow. The original champion registry workflow is intentionally replaced with explicit local model selection.
- Predict API validates complete schema, finite readings, duplicates and consecutive cycles for the selected engine; sorts and aligns output rows with features; supports CSV and whitespace-separated TXT. Limits file upload to 20 MiB and inference input to 100,000 rows.
- Local Streamlit dashboard: RUL line, illustrative threshold bands, upward prediction consistency counter, raw SHAP contribution chart (optional tree model support), CSV and HTML reports.
- Prediction summary history stored in SQLite by default, PostgreSQL optional. No sensor rows stored in history.
- Explicit provenance, independently generated benchmark table, no copied performance claims.

## Apply the update to your existing Windows clone

Keep your existing `data/`, `models/`, `.venv/`, and Git history. Make a backup or commit your changes first. Extract the supplied update archive to a separate directory and copy its contents into the existing project root. Do not delete the original data or models. The ZIP contains source only; no model weights or datasets.

PowerShell (from project root; stop old servers before replacing code):

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

If starting fresh, install 64-bit Python 3.11 and use `py -3.11 -m venv .venv`. Obtain C-MAPSS data from its authorized source or retain the data already in your original clone. Expected layout:
```
data/raw/CMAPSSData/train_FD001.txt
data/raw/CMAPSSData/test_FD001.txt
data/raw/CMAPSSData/RUL_FD001.txt
```
Other FD datasets have corresponding filenames. Use dataset terms and cite NASA.

## Train independently

Run the following from the repository root. Start with a quick fixed Ridge baseline, then tuned XGBoost.

```powershell
python -m src.train --dataset FD001 --model Ridge --trials 0 --folds 3
python -m src.train --dataset FD001 --model XGBoost --trials 5 --folds 3
```

Training generates features in memory directly from raw data, so a preprocessed CSV is optional. To inspect the feature table separately: `python -m src.feature_engineering`.

Models are saved as `models/PredictIQ Ridge - FD001.pkl` and `models/PredictIQ XGBoost - FD001.pkl`. Only the named PredictIQ model is replaced in subsequent runs; original upstream models are untouched. Use trusted local model artifacts only: joblib files can execute code when loaded.

Reported metrics in `artifacts/predictiq_metrics/` reflect real execution. CV RMSE uses capped training targets; official test RMSE, MAE and NASA asymmetric score use uncapped actual targets. Do not compare unlike evaluation protocols, tune on the test set, or claim performance until your own training finishes. Repeatedly choosing models based on the official test results would make the test no longer a truly untouched benchmark.

## Independently reproduced FD001 benchmark

The training run used 100 engines, 20,131 usable training rows, 235 features, and three engine-grouped cross-validation folds. The official held-out test dataset contained 100 engines and 12,596 usable rows.

| Model | CV RMSE (capped targets) | Test last-cycle RMSE | Test last-cycle MAE | Test NASA score | Test all-cycle RMSE |
|---|---:|---:|---:|---:|---:|
| Ridge (baseline) | 16.58 | 17.13 | 13.65 | 428.15 | 54.76 |
| XGBoost (5 Optuna trials) | 15.37 | 16.51 | 12.22 | 430.75 | 55.12 |

XGBoost had approximately 3.6% lower last-cycle RMSE and 10.5% lower last-cycle MAE than Ridge on this benchmark; Ridge performed slightly better on the NASA score and all-cycle RMSE. These are results for FD001, not a validated real-world maintenance system or a guarantee of generalization.

Open the optional tracking UI in another terminal:
```powershell
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```
This experiment uses local MLflow logging rather than automatic test-driven model promotion. For a quick diagnostic only, `--no-mlflow` skips tracking.

## Start both services

Terminal 1 (project root):
```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Terminal 2 (project root, activate the same venv):
```powershell
python -m streamlit run frontend/streamlit_app.py
```
Open http://localhost:8501 and choose an independently trained model when available. The bundled example contains engine 50 and eight consecutive input cycles. Uploaded files may be headed CSV, headerless CSV or whitespace TXT with 26 C-MAPSS columns. Use at least six consecutive cycles for the selected engine. API docs: http://localhost:8000/docs.

For a different API address, set `$env:PREDICTIQ_API_URL` in the frontend terminal. Keep the API bound to localhost by default. This app has no user authentication; do not expose prediction history or uploads to untrusted networks without auth, limits, TLS and user isolation.

## PostgreSQL (optional)

SQLite requires no configuration. To switch history storage to your local PostgreSQL database, create a dedicated database and restricted database user in PostgreSQL, install requirements, and set the environment variable in the backend terminal before starting it. Example (replace placeholders; avoid committing real credentials):

```powershell
$env:PREDICTIQ_DATABASE_URL = "postgresql://USERNAME:PASSWORD@localhost:5432/predictiq"
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The application creates the prediction_history table using the configured database. SQLite and PostgreSQL histories are separate; existing data is not migrated automatically. Delete the environment variable to return to SQLite. If using SQLite, history defaults to runtime/history.sqlite3. A different path can be set via PREDICTIQ_HISTORY_PATH. Models can be relocated via PREDICTIQ_MODELS_DIR.

## API

| Route | Description |
|---|---|
| GET /health | API liveness |
| GET /models | Trusted local model filenames (without .pkl) |
| POST /predict | JSON sensor columns |
| POST /predict_from_uploaded_file | Sensor file |
| GET /history | Stored prediction summaries |
| GET /benchmarks | Independently trained evaluation reports |

## Tests and limitations

Run `python -m unittest discover -s tests -v`. Tests use synthetic sensor rows and a locally fitted toy Ridge pipeline, not the NASA benchmark. They check input handling, prediction alignment, provenance, persistence, reporting logic and training/evaluation on synthetic data. PostgreSQL and SHAP require separate smoke tests with real services/models; the supplied archive does not include a trained model, actual C-MAPSS metrics or a publicly deployed service. Predictions are point estimates, not uncertainty intervals. The UI's risk bands and consistency counter are illustrative only.

## Resume guidance

After completing and verifying training, describe the work as an extension of an open-source project. Cite actual evaluation numbers from your own benchmark JSON. Do not attribute upstream features or reported accuracy to your own development. Keep the original MIT copyright notice when publishing this fork.

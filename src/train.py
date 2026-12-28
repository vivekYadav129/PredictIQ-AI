"""CPU-first training: engine-grouped CV, independent test metrics and optional MLflow."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_preprocessing import load_config, load_raw_data
from src.feature_engineering import build_features
from src.evaluate import evaluate_pipeline
from src.predict import model_directory

MODELS = ("Ridge", "XGBoost", "LightGBM", "RandomForest")


def build_model(name, params):
    if name == "Ridge":
        model = Ridge(**params)
    elif name == "XGBoost":
        from xgboost import XGBRegressor
        model = XGBRegressor(tree_method="hist", device="cpu", n_jobs=2, random_state=42, verbosity=0, **params)
    elif name == "LightGBM":
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(device="cpu", n_jobs=2, random_state=42, verbosity=-1, **params)
    elif name == "RandomForest":
        model = RandomForestRegressor(n_jobs=2, random_state=42, **params)
    else:
        raise ValueError(f"Unsupported model: {name}")
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def parameter_space(trial, name):
    if name == "Ridge":
        return {"alpha": trial.suggest_float("alpha", 0.01, 20, log=True)}
    params = {"n_estimators": trial.suggest_int("n_estimators", 50, 200, step=50),
              "max_depth": trial.suggest_int("max_depth", 2, 6)}
    if name != "RandomForest":
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.03, 0.2, log=True)
    return params


def train(config, dataset, name, trials=5, folds=3, tracking=True):
    """Test set is used once after CV tuning, never for parameter choice."""
    root = Path(config["mlflow"]["artifact"])
    report_dir = root / "predictiq_metrics"
    report_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw_data(config, f"train_{dataset}.txt")
    raw["RUL"] = (raw.groupby("engine_id").cycle.transform("max") - raw.cycle).clip(upper=config["feature_engineering"]["rul_clip"])
    prepared = build_features(raw, config)
    if prepared.empty or prepared.engine_id.nunique() < folds:
        raise ValueError("Not enough training engines/rows for grouped cross-validation.")
    X = prepared.drop(columns=[c for c in config["training"]["non_feature_columns"] if c in prepared])
    y, groups = prepared.RUL, prepared.engine_id
    cv = GroupKFold(n_splits=folds)
    def score(params):
        scores = cross_val_score(build_model(name, params), X, y, groups=groups,
                                 cv=cv, scoring="neg_root_mean_squared_error", error_score="raise", n_jobs=1)
        return float(-scores.mean())

    if tracking:
        import mlflow
        mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
        mlflow.set_experiment("PredictIQ AI")
        run_context = mlflow.start_run(run_name=f"{name}-{dataset}")
    else:
        mlflow = None
        run_context = nullcontext()

    with run_context:
        if trials:
            import optuna
            study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
            study.optimize(lambda trial: score(parameter_space(trial, name)), n_trials=trials, n_jobs=1)
            params, cv_rmse = study.best_params, float(study.best_value)
        else:
            params = {"alpha": 1.0} if name == "Ridge" else {"n_estimators": 100, "max_depth": 4}
            cv_rmse = score(params)
        pipeline = build_model(name, params)
        pipeline.fit(X, y)
        metrics, last = evaluate_pipeline(pipeline, config, dataset)
        # Distinct name: never overwrite upstream model files.
        model_name = f"PredictIQ {name} - {dataset}"
        model_path = model_directory() / f"{model_name}.pkl"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        run = datetime.now(timezone.utc)
        report = {"model_name": model_name, "dataset": dataset, "trained_at": run.isoformat(),
                  "cv_rmse_capped_target": cv_rmse, "training_engines": int(groups.nunique()),
                  "training_rows": len(X), "features": X.shape[1], "cv_folds": folds,
                  "optimization_trials": trials, "params": params, **metrics}
        # Save versioned report and model atomically; only replace own model after evaluation.
        temp = model_path.with_suffix(".tmp")
        joblib.dump(pipeline, temp)
        temp.replace(model_path)
        report_file = report_dir / f"{model_name}.json"
        report_file.write_text(json.dumps(report, indent=2, allow_nan=False))
        csv_path = report_dir / f"{model_name}-last-cycles.csv"
        last.to_csv(csv_path, index=False)
        if mlflow:
            mlflow.log_params({"dataset": dataset, "model": name, "folds": folds, "trials": trials, **params})
            mlflow.log_metrics({k: float(v) for k,v in report.items() if isinstance(v,(int,float))})
            mlflow.log_artifact(str(report_file))
            mlflow.log_artifact(str(csv_path))
            mlflow.log_artifact(str(model_path), artifact_path="trained_model")
        return report


def main():
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["FD001","FD002","FD003","FD004"], default=config["data"]["dataset"])
    parser.add_argument("--model", choices=MODELS, default="XGBoost")
    parser.add_argument("--trials", type=int, default=config["training"]["n_trials"], help="0 for fixed baseline")
    parser.add_argument("--folds", type=int, default=config["training"]["cv_folds"])
    parser.add_argument("--no-mlflow", action="store_true", help="Skip tracking for a quick smoke test")
    args = parser.parse_args()
    if args.trials < 0 or args.folds < 2:
        parser.error("Use nonnegative trials and at least 2 folds.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    report = train(config,args.dataset,args.model,args.trials,args.folds,not args.no_mlflow)
    print(json.dumps(report,indent=2))

if __name__ == "__main__":
    main()

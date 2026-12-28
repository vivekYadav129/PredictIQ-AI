"""Evaluation of the official held-out C-MAPSS test engines."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from src.data_preprocessing import load_config, load_raw_data
from src.feature_engineering import build_features


def nasa_asymmetric_score(actual, predicted):
    diff = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    return float(np.expm1(np.where(diff < 0, -diff / 13., diff / 10.)).sum())


def prepare_test_data(config, dataset):
    raw = load_raw_data(config, f"test_{dataset}.txt")
    target_path = Path(config["data"]["raw_path"]) / f"RUL_{dataset}.txt"
    targets = pd.read_csv(target_path, sep=r"\s+", header=None).iloc[:, 0]
    if len(targets) != raw.engine_id.nunique() or not np.isfinite(targets).all() or (targets < 0).any():
        raise ValueError("Test labels do not match the number of engines or contain invalid RUL.")
    mapping = dict(zip(range(1, len(targets)+1), targets))
    actual = raw.engine_id.map(mapping) + raw.groupby("engine_id").cycle.transform("max") - raw.cycle
    if actual.isna().any():
        raise ValueError("Unknown engine in the official test labels.")
    truth = raw[["engine_id", "cycle"]].assign(actual_rul=actual)
    features = build_features(raw, config)
    return features.merge(truth, on=["engine_id","cycle"], validate="one_to_one")


def evaluate_pipeline(pipeline, config, dataset):
    test = prepare_test_data(config, dataset)
    if test.empty:
        raise ValueError("No test rows remaining after lag features.")
    pred = np.maximum(pipeline.predict(test[list(pipeline.feature_names_in_)]), 0)
    data = test[["engine_id","cycle","actual_rul"]].copy()
    data["predicted_rul"] = pred
    last = data.sort_values("cycle").groupby("engine_id", sort=False).tail(1)
    diff = last.predicted_rul - last.actual_rul
    metrics = {"test_engines": len(last), "test_rows": len(data),
               "test_last_rmse": float(np.sqrt(np.mean(diff**2))),
               "test_last_mae": float(np.mean(abs(diff))),
               "test_last_nasa_score": nasa_asymmetric_score(last.actual_rul, last.predicted_rul),
               "test_all_rmse": float(np.sqrt(np.mean((data.predicted_rul-data.actual_rul)**2)))}
    return metrics, last


def main():
    from src.predict import load_pipeline
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="A trusted local model name from /models")
    parser.add_argument("--dataset", choices=["FD001","FD002","FD003","FD004"], default="FD001")
    args = parser.parse_args()
    metrics, _ = evaluate_pipeline(load_pipeline(args.model), load_config(), args.dataset)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()

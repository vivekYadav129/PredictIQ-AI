"""Load trusted local scikit-learn pipelines and align predictions to input cycles."""
import os
from pathlib import Path
import joblib
import numpy as np
from src.data_preprocessing import load_config
from src.feature_engineering import build_features
from src.data_schema import select_engine, validate_sensor_frame


def model_directory():
    return Path(os.environ.get("PREDICTIQ_MODELS_DIR", str(Path(__file__).resolve().parents[1]/"models"))).resolve()


def list_models():
    directory = model_directory()
    return sorted(p.stem for p in directory.glob("*.pkl") if p.is_file() and not p.is_symlink())


def load_pipeline(model_name):
    # Only explicitly listed trusted local model files, never a path supplied by a caller.
    if model_name not in list_models():
        raise FileNotFoundError(f"Unknown model: {model_name}")
    return joblib.load(model_directory() / f"{model_name}.pkl")


def predict_batch(frame, engine_id, model_name, include_shap=False):
    config = load_config()
    frame = validate_sensor_frame(frame)
    selected = select_engine(frame, engine_id, max(config["feature_engineering"]["lag_steps"])+1)
    featured = build_features(selected, config)
    pipeline = load_pipeline(model_name)
    X = featured[list(pipeline.feature_names_in_)]
    raw = np.asarray(pipeline.predict(X), dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("Model returned non-finite predictions.")
    output = featured[list(selected.columns)].copy()
    output["predicted_RUL"] = np.maximum(raw, 0)
    explanation = None
    shap_warning = None
    if include_shap:
        try:
            import shap
            scaler, model = pipeline.named_steps["scaler"], pipeline.named_steps["model"]
            scaled = scaler.transform(X.tail(100))
            if model.__class__.__name__ == "Ridge":
                shap_warning = "SHAP explanations for Ridge are not enabled in this dashboard."
            else:
                explainer = shap.TreeExplainer(model)
                values = explainer.shap_values(scaled)
                base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
                explanation = {"shap_values": np.asarray(values).tolist(), "base_value": base,
                               "feature_names": list(X.columns), "X": scaled.tolist()}
        except Exception as exc:
            shap_warning = f"SHAP unavailable for this model ({type(exc).__name__}). Prediction is unchanged."
    return output, explanation, shap_warning

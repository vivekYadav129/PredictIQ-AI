"""Local in-process inference for the hosted educational demo.

Only the owner's reviewed model artifacts are loadable. Visitor histories live
in Streamlit session state, never in a shared database or a public endpoint.
"""
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import uuid
import logging
import pandas as pd
from src.data_schema import COLUMNS, validate_sensor_frame
from src.diagnostics import summarize_predictions
from src.predict import list_models, predict_batch

ROOT = Path(__file__).resolve().parents[1]
MAX_ROWS = 5_000
MAX_BYTES = 2 * 1024 * 1024
ALLOWED_MODELS = {"PredictIQ Ridge - FD001", "PredictIQ XGBoost - FD001"}
logger = logging.getLogger(__name__)


def allowed_models():
    return [name for name in list_models() if name in ALLOWED_MODELS]


def parse_upload(name: str, content: bytes):
    if not content or len(content) > MAX_BYTES:
        raise ValueError("Public demo uploads must be nonempty and at most 2 MiB.")
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(io.BytesIO(content), nrows=MAX_ROWS + 1)
        if set(frame.columns) != set(COLUMNS):
            frame = pd.read_csv(io.BytesIO(content), header=None, nrows=MAX_ROWS + 1)
            if frame.shape[1] != len(COLUMNS):
                raise ValueError("CSV must have 26 C-MAPSS columns.")
            frame.columns = COLUMNS
    elif suffix == ".txt":
        frame = pd.read_csv(io.BytesIO(content), sep=r"\s+", header=None, nrows=MAX_ROWS + 1)
        if frame.shape[1] != len(COLUMNS):
            raise ValueError("TXT must have 26 whitespace-separated C-MAPSS columns.")
        frame.columns = COLUMNS
    else:
        raise ValueError("Use CSV or TXT.")
    return validate_sensor_frame(frame, max_rows=MAX_ROWS)


def dispatch(method, path, session, **kwargs):
    """Mirror the local dashboard's HTTP response contract without serving HTTP."""
    if method == "GET" and path == "/models":
        return allowed_models()
    if method == "GET" and path == "/history":
        return list(session.get("demo_history", []))
    if method == "GET" and path == "/benchmarks":
        reports = []
        for name in sorted(ALLOWED_MODELS):
            file = ROOT / "reports" / f"{name}.json"
            if file.is_file():
                reports.append(json.loads(file.read_text()))
        return reports
    if method != "POST" or path not in {"/predict", "/predict_from_uploaded_file"}:
        raise ValueError("Unsupported demo operation.")
    params = kwargs.get("params", {})
    model = params.get("model_name")
    if model not in allowed_models():
        raise ValueError("Select one of the owner's published PredictIQ models.")
    try:
        if path == "/predict":
            frame = validate_sensor_frame(pd.DataFrame(kwargs["json"]), max_rows=MAX_ROWS)
        else:
            name, content, _ = kwargs["files"]["file"]
            frame = parse_upload(name, content)
        want_shap = bool(params.get("include_shap"))
        # SHAP is computed for the last 100 feature rows, but keep the demo workload limited.
        compute_shap = want_shap and len(frame) <= 500
        output, shap_data, shap_warning = predict_batch(frame, int(params["engine_id"]), model, compute_shap)
        if want_shap and not compute_shap:
            shap_warning = "SHAP is available for up to 500 input rows in the public demo."
        summary = summarize_predictions(output)
    except (ValueError, KeyError, UnicodeError) as exc:
        raise ValueError(str(exc)) from exc
    except Exception as exc:
        logger.exception("Demo inference error")
        raise ValueError("Model inference failed. The owner should check the hosted logs.") from exc
    record = {"id": str(uuid.uuid4()), "created_at": datetime.now(timezone.utc).isoformat(),
              "model_name": model, **summary}
    session["demo_history"] = [record, *session.get("demo_history", [])][:50]
    result = {"df_pred": output.to_dict(), "summary": summary, "model_name": model, "history_id": record["id"]}
    if shap_data is not None:
        result["shap_data"] = shap_data
    if shap_warning:
        result["shap_warning"] = shap_warning
    return result

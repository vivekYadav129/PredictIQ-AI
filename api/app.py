"""Prediction and history routes."""
import io
import json
import logging
from pathlib import Path
from typing import Annotated
from fastapi import APIRouter, HTTPException, Query, UploadFile
import pandas as pd
from pydantic import ConfigDict, create_model
from src.data_schema import COLUMNS
from src.predict import list_models, predict_batch
from src.diagnostics import summarize_predictions
from src.history import save_prediction, recent_history

router = APIRouter()
logger = logging.getLogger(__name__)
SAMPLE = json.loads((Path(__file__).resolve().parents[1]/"frontend"/"sample_data.json").read_text())
SensorBatchInput = create_model("SensorBatchInput", __config__=ConfigDict(extra="forbid", json_schema_extra={"example":SAMPLE}),
                                **{column:(list[float], ...) for column in COLUMNS})
MAX_UPLOAD = 20 * 1024 * 1024


def predict_response(frame, engine_id, model_name, include_shap):
    try:
        df, shap_data, shap_warning = predict_batch(frame, engine_id, model_name, include_shap)
        summary = summarize_predictions(df)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("Model inference failed")
        raise HTTPException(500, "Model inference failed. Check server logs and model compatibility.") from exc
    result = {"df_pred": df.to_dict(), "summary": summary, "model_name": model_name}
    if shap_data is not None:
        result["shap_data"] = shap_data
    if shap_warning:
        result["shap_warning"] = shap_warning
    try:
        result["history_id"] = save_prediction(model_name, summary)
    except Exception:
        logger.exception("History storage failed")
        result["history_warning"] = "Prediction generated; history storage is unavailable."
    return result


@router.post("/predict")
def predict_from_json(data: SensorBatchInput, engine_id: Annotated[int, Query(ge=1)] = 50,
                      model_name: str = "LightGBM - FD001", include_shap: bool = False):
    try:
        frame = pd.DataFrame(data.model_dump())
    except ValueError as exc:
        raise HTTPException(422, "All sensor columns must have equal lengths.") from exc
    return predict_response(frame, engine_id, model_name, include_shap)


@router.post("/predict_from_uploaded_file")
def predict_from_file(file: UploadFile, engine_id: Annotated[int, Query(ge=1)] = 50,
                      model_name: str = "LightGBM - FD001", include_shap: bool = False):
    content = file.file.read(MAX_UPLOAD+1)
    if len(content) > MAX_UPLOAD:
        raise HTTPException(413, "Upload limit is 20 MB.")
    try:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix == ".csv":
            frame = pd.read_csv(io.BytesIO(content))
            if set(frame.columns) != set(COLUMNS):
                frame = pd.read_csv(io.BytesIO(content), header=None)
                if frame.shape[1] != len(COLUMNS):
                    raise ValueError("CSV must contain 26 C-MAPSS columns.")
                frame.columns = COLUMNS
        elif suffix == ".txt":
            frame = pd.read_csv(io.BytesIO(content), sep=r"\s+", header=None)
            if frame.shape[1] != len(COLUMNS):
                raise ValueError("TXT must contain 26 whitespace-separated columns.")
            frame.columns = COLUMNS
        else:
            raise ValueError("Use a .csv or .txt sensor file.")
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(422,str(exc)) from exc
    return predict_response(frame, engine_id, model_name, include_shap)


@router.get("/models")
def load_models_names():
    return list_models()


@router.get("/history")
def history(limit: Annotated[int, Query(ge=1, le=200)] = 50):
    try:
        return recent_history(limit)
    except Exception as exc:
        logger.exception("History unavailable")
        raise HTTPException(503,"History storage is unavailable.") from exc


@router.get("/benchmarks")
def benchmarks():
    reports = Path(__file__).resolve().parents[1]/"artifacts"/"predictiq_metrics"
    results = []
    for file in sorted(reports.glob("*.json")):
        try:
            results.append(json.loads(file.read_text()))
        except (ValueError,OSError):
            logger.warning("Skipping unreadable benchmark: %s", file.name)
    return results

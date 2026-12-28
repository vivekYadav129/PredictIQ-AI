"""Portfolio demonstration rules, not actual airworthiness or maintenance advice."""
import math
import pandas as pd

def risk_band(rul: float) -> str:
    if not math.isfinite(rul) or rul < 0:
        raise ValueError("RUL must be a finite non-negative number.")
    return "Elevated" if rul <= 30 else "Watch" if rul <= 60 else "Lower"

def summarize_predictions(predictions: pd.DataFrame) -> dict:
    if predictions.empty:
        raise ValueError("No predictions available.")
    ordered = predictions.sort_values("cycle")
    if ordered["engine_id"].nunique() != 1:
        raise ValueError("Summaries describe one engine.")
    rul = float(ordered.predicted_RUL.iloc[-1])
    increases = int((ordered.predicted_RUL.diff() > 1e-6).sum())
    return {"engine_id": int(ordered.engine_id.iloc[-1]), "cycle": int(ordered.cycle.iloc[-1]),
            "latest_rul": rul, "risk_band": risk_band(rul),
            "upward_steps": increases, "prediction_count": int(len(ordered)),
            "change_from_first": float(rul - ordered.predicted_RUL.iloc[0])}

"""Validation for NASA C-MAPSS-shaped sensor readings."""
import numpy as np
import pandas as pd

COLUMNS = ["engine_id", "cycle", *[f"op_setting_{i}" for i in range(1,4)],
           *[f"s{i}" for i in range(1,22)]]
MAX_INPUT_ROWS = 100_000


def validate_sensor_frame(frame: pd.DataFrame, *, max_rows: int = MAX_INPUT_ROWS) -> pd.DataFrame:
    if not 1 <= len(frame) <= max_rows:
        raise ValueError(f"Provide 1 to {max_rows:,} sensor rows.")
    if frame.columns.duplicated().any() or set(frame.columns) != set(COLUMNS):
        raise ValueError("Expected exactly these columns: " + ", ".join(COLUMNS))
    frame = frame.loc[:, COLUMNS].copy()
    for column in COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("All readings must be finite numeric values.")
    for column in ("engine_id", "cycle"):
        values = frame[column]
        if ((values < 1) | (values > 2_147_483_647) | (values % 1 != 0)).any():
            raise ValueError(f"{column} must contain positive integers.")
        frame[column] = values.astype("int64")
    if frame.duplicated(["engine_id", "cycle"]).any():
        raise ValueError("Duplicate engine/cycle readings are not allowed.")
    return frame.sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def select_engine(frame: pd.DataFrame, engine_id: int, min_rows: int) -> pd.DataFrame:
    rows = frame.loc[frame.engine_id.eq(engine_id)].copy()
    if len(rows) < min_rows:
        raise ValueError(f"Engine {engine_id} needs at least {min_rows} rows; found {len(rows)}.")
    if not rows.cycle.diff().dropna().eq(1).all():
        raise ValueError("Selected engine cycles must be consecutive; fill missing cycles before prediction.")
    return rows.reset_index(drop=True)

"""Evidently drift report (HTML). Optional: returns None if evidently is not installed."""
from pathlib import Path
import pandas as pd
from .core import FEATURES, NUMERIC, CATEGORICAL

def build(ref: pd.DataFrame, cur: pd.DataFrame, path) -> dict | None:
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        return None
    cols = FEATURES + ["cal_prob"]
    dd = DataDefinition(numerical_columns=NUMERIC + ["cal_prob"], categorical_columns=CATEGORICAL)
    snap = Report([DataDriftPreset()]).run(Dataset.from_pandas(cur[cols].copy(), data_definition=dd),
                                           Dataset.from_pandas(ref[cols].copy(), data_definition=dd))
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    snap.save_html(str(path))
    first = snap.dict()["metrics"][0]["value"]
    return {"path": str(path), "drifted_columns": int(first["count"]), "drift_share": float(first["share"])}

"""Loading and calling the calibrated XGBoost models."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from preprocess import ABSOLUTE, CHANGE, ModelInput

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"

FEATURE_NAMES = {
    ABSOLUTE: ["n_chemo", "delta", "basocount"],
    CHANGE: ["n_chemo", "delta", "bac_change_0_1"],
}

MODEL_FILES = {
    ABSOLUTE: MODEL_DIR / "oxaliplatin_hsr_xgb_calibrated.pkl",
    CHANGE: MODEL_DIR / "oxaliplatin_hsr_xgb_change_calibrated.pkl",
}


@lru_cache(maxsize=2)
def load_model(name: str = ABSOLUTE):
    """Load one pickled CalibratedClassifierCV, once per process."""
    if name not in MODEL_FILES:
        raise ValueError(f"Unknown model {name!r}.")
    model = joblib.load(MODEL_FILES[name])
    stored = list(getattr(model, "feature_names_in_", FEATURE_NAMES[name]))
    if stored != FEATURE_NAMES[name]:
        raise RuntimeError(
            f"The {name} model expects features {stored}, "
            f"this code supplies {FEATURE_NAMES[name]}."
        )
    return model


def predict_probability(model_input: ModelInput, model=None) -> float:
    """Calibrated probability of an immediate hypersensitivity reaction."""
    model = model or load_model(model_input.model)
    frame = pd.DataFrame(
        [model_input.as_row()], columns=FEATURE_NAMES[model_input.model]
    )
    return float(model.predict_proba(frame)[0, 1])

"""Static inference: load the fitted training pipeline once, never fit on stream."""
import json
from pathlib import Path
from functools import lru_cache
import joblib
import numpy as np
from common import FEATURES, ROOT, load_manifest

@lru_cache(maxsize=1)
def fitted():
    artifact = joblib.load(Path(__file__).with_name("trained.joblib"))
    if artifact["dataset_id"] != load_manifest(ROOT / "data")["dataset_id"] or artifact["features"] != FEATURES:
        raise ValueError("Model and dataset mismatch. Run train_models.py.")
    return artifact["model"]

def predict(historical_data, sample_json):
    sample = json.loads(sample_json)
    return int(fitted().predict(np.array([[sample[k] for k in FEATURES]], dtype=float))[0])

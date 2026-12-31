"""Causal rolling outlier detector: only earlier unlabelled records and training."""
import json
from functools import lru_cache
import numpy as np
from common import FEATURES

WINDOW = 400
RIDGE = 0.15

def matrix(rows):
    return np.log1p(np.asarray([[r[k] for k in FEATURES] for r in rows], dtype=float))

def predict(historical_data, sample_json):
    train = historical_data["train"]
    stream = historical_data["stream"]
    # Use labels only for the historical fraud-rate estimate, never for fitting
    # a direction or score, and never read stream labels.
    rate = np.mean([r["label"] for r in train])
    past = stream[-WINDOW:]
    ref = matrix(train[-(WINDOW-len(past)):] + past if len(past) < WINDOW else past)
    x = matrix([json.loads(sample_json)])[0]
    center = np.median(ref, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(ref-center), axis=0), 0.05)
    z = (ref-center)/scale
    # Winsorize for robust covariance estimation; regularize collinearity.
    clipped = np.clip(z, -3, 3)
    covariance = np.cov(clipped, rowvar=False) + RIDGE * np.eye(len(FEATURES))
    precision = np.linalg.inv(covariance)
    past_scores = np.einsum("ij,jk,ik->i", z, precision, z)
    current = (x-center)/scale
    score = float(current @ precision @ current)
    threshold = float(np.quantile(past_scores, 1-rate))
    return int(score > threshold)

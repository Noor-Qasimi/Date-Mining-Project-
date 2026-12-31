"""Shared feature schema, dataset checks, and Gaussian RBF transformer."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from phase1 import FEATURE_NAMES, load_manifest

ROOT = Path(__file__).resolve().parent
FEATURES = list(FEATURE_NAMES)
MODELS = {
    "Logistic Regression": ROOT / "step3/model_1",
    "Decision Tree": ROOT / "step3/model_2",
    "Random Forest": ROOT / "step3/model_3",
    "RBF Network": ROOT / "step3/model_4",
    "Dynamic": ROOT / "step4/model_dynamic",
}

def load_split(split):
    x = pd.read_csv(ROOT / "data" / f"{split}_features.csv")
    y = pd.read_csv(ROOT / "data" / f"{split}_labels.csv")
    assert set(x.event_id) == set(y.event_id)
    d = x.merge(y, on="event_id", validate="one_to_one").sort_values("event_time_sh")
    assert len(d) == {"train": 2000, "test": 200}[split]
    assert set(d.label) == {0, 1}
    return d.reset_index(drop=True)

class GaussianRBF(BaseEstimator, TransformerMixin):
    """K-means centers, Gaussian similarities, width from center distances."""
    def __init__(self, n_centers=20, width=1.0, random_state=42):
        self.n_centers = n_centers
        self.width = width
        self.random_state = random_state

    def fit(self, X, y=None):
        km = KMeans(n_clusters=self.n_centers, n_init=10, random_state=self.random_state)
        self.centers_ = km.fit(X).cluster_centers_
        distances = euclidean_distances(self.centers_)
        distances = distances[np.triu_indices(len(self.centers_), k=1)]
        self.sigma_ = max(float(np.median(distances)) * self.width, 1e-8)
        return self

    def transform(self, X):
        return np.exp(-euclidean_distances(X, self.centers_, squared=True) / (2 * self.sigma_ ** 2))

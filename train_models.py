"""Fit static models using only historical training rows; select by CV fraud F1."""
import json
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from common import ROOT, FEATURES, MODELS, GaussianRBF, load_split, load_manifest

def main():
    manifest = load_manifest(ROOT / "data")
    train = load_split("train")
    X, y = train[FEATURES].to_numpy(), train.label.to_numpy()
    imputer = lambda: SimpleImputer(strategy="median")
    lr = lambda: LogisticRegression(max_iter=2000, random_state=42)
    specs = [
        (Pipeline([("impute", imputer()), ("scale", StandardScaler()), ("clf", lr())]),
         {"clf__C": [.1, 1, 10], "clf__class_weight": [None, "balanced"]}),
        (Pipeline([("impute", imputer()), ("clf", DecisionTreeClassifier(random_state=42))]),
         {"clf__max_depth": [3, 5, 8, None], "clf__min_samples_leaf": [5, 15], "clf__class_weight": [None, "balanced"]}),
        (Pipeline([("impute", imputer()), ("clf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1))]),
         {"clf__max_depth": [5, 10, None], "clf__min_samples_leaf": [2, 8], "clf__class_weight": [None, "balanced"]}),
        (Pipeline([("impute", imputer()), ("scale", StandardScaler()), ("rbf", GaussianRBF()), ("clf", lr())]),
         {"rbf__n_centers": [12, 24], "rbf__width": [.4, .8], "clf__C": [1, 10], "clf__class_weight": [None, "balanced"]}),
    ]
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    records = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for (name, folder), (pipeline, grid) in zip(MODELS.items(), specs):
        search = GridSearchCV(pipeline, grid, scoring="f1", cv=cv, n_jobs=1, refit=True, error_score="raise")
        search.fit(X, y)
        joblib.dump({"model": search.best_estimator_, "dataset_id": manifest["dataset_id"], "features": FEATURES}, folder / "trained.joblib", compress=3)
        pd.DataFrame(search.cv_results_).to_csv(out / f"cv_{folder.name}.csv", index=False)
        records.append(dict(model=name, cv_f1=search.best_score_, parameters=search.best_params_))
        print(records[-1], flush=True)
    (out / "training_summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()

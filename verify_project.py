"""Audit preserved data, fitted model predictions, and causal context sensitivity."""
import importlib.util
import json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from common import ROOT, MODELS, FEATURES, load_manifest, load_split

def main():
    manifest=load_manifest(ROOT/"data")
    train=load_split("train")
    training=train[FEATURES+["label"]].to_dict("records")
    for folder in list(MODELS.values())[:-1]:
        artifact=joblib.load(folder/"trained.joblib")
        assert artifact["dataset_id"]==manifest["dataset_id"]
        for path in [folder/"test",folder]:
            output=pd.read_json(path/"outputs.json")
            pred=artifact["model"].predict(output[FEATURES].to_numpy())
            assert np.array_equal(pred,output.prediction)
    folder=MODELS["Dynamic"]
    spec=importlib.util.spec_from_file_location("dynamic_audit",folder/"model.py")
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    stream=pd.read_json(folder/"outputs.json")
    past=stream[FEATURES].to_dict("records")
    # Replay every dynamic decision using only its causal prefix.
    for path in [folder/"test",folder]:
        d=pd.read_json(path/"outputs.json")
        history=[]
        for row in d.to_dict("records"):
            sample={k:row[k] for k in FEATURES}
            actual=mod.predict({"train":training,"stream":history},json.dumps(sample))
            assert actual==row["prediction"]
            history.append(sample)
    # Post-run, label-free demonstration of history sensitivity, not a score or
    # tuning procedure. Compare the same vector against two hypothetical prefixes.
    for i in range(2400, len(past)):
        sample=json.dumps(past[i])
        early=mod.predict({"train":training,"stream":past[:400]},sample)
        late=mod.predict({"train":training,"stream":past[:2400]},sample)
        if early!=late:
            result=dict(sample_event_id=stream.iloc[i].event_id,early_history_events=400,
                        late_history_events=2400,prediction_early=early,prediction_late=late,
                        note="Counterfactual replay, not an actual chronological prediction; no labels consulted.")
            (ROOT/"results/context_sensitivity.json").write_text(json.dumps(result,indent=2))
            break
    else: raise AssertionError("No context-sensitive example found")
    print("Verified saved pipelines, all causal dynamic predictions, manifest, and context sensitivity.")
if __name__=="__main__": main()

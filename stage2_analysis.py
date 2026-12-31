"""Read-only diagnostic evaluation of the four fitted static pipelines.

No fitting, threshold selection or model selection uses test labels.
Existing data, trained pipelines and simulator outputs are not overwritten.
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_curve, roc_auc_score, precision_recall_curve,
                             average_precision_score, confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score)
from common import ROOT, FEATURES, MODELS, load_split, load_manifest

OUT = ROOT / "stage2_outputs"
COLORS = ["#3973a8", "#db8840", "#279988", "#8559a2"]

def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=190, bbox_inches="tight")
    plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True)
    manifest = load_manifest(ROOT / "data")
    test = load_split("test")
    x, y = test[FEATURES].to_numpy(), test.label.to_numpy()
    prior = float(y.mean())
    previous = pd.read_csv(ROOT / "results/metrics.csv").query("split == 'test'").set_index("model")
    summary = json.loads((ROOT / "results/training_summary.json").read_text())
    static = list(MODELS.items())[:4]
    names = [name for name, _ in static]
    ranking, probabilities, matrices, cv_stats, cv_folds, roc_points, pr_points = [], [], [], [], [], [], []
    fig_roc, ax_roc = plt.subplots(figsize=(7.1, 4.7))
    fig_pr, ax_pr = plt.subplots(figsize=(7.1, 4.7))
    cm_fig, cm_axes = plt.subplots(2, 2, figsize=(7.5, 6.6))
    for i, (name, folder) in enumerate(static):
        artifact = joblib.load(folder / "trained.joblib")
        assert artifact["dataset_id"] == manifest["dataset_id"] and artifact["features"] == FEATURES
        model = artifact["model"]
        positive_col = list(model.classes_).index(1)
        scores = model.predict_proba(x)[:, positive_col]
        pred = model.predict(x)
        assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
        # Verify the same IDs/features/labels and class decisions as the simulator.
        p = pd.read_json(folder / "test/outputs.json")
        l = pd.read_json(folder / "test/labels.json")
        assert len(p) == len(l) == len(test) and set(p.event_id) == set(l.event_id) == set(test.event_id)
        original = p.merge(l, on="event_id", validate="one_to_one").set_index("event_id").loc[test.event_id]
        np.testing.assert_array_equal(original.label.to_numpy(), y)
        np.testing.assert_allclose(original[FEATURES].to_numpy(), x)
        np.testing.assert_array_equal(original.prediction.to_numpy(), pred)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        values = [accuracy_score(y,pred), precision_score(y,pred,zero_division=0),
                  recall_score(y,pred,zero_division=0), f1_score(y,pred,zero_division=0)]
        np.testing.assert_allclose(values, previous.loc[name,["accuracy","precision","recall","f1"]].to_numpy(dtype=float))
        matrices.append(dict(model=name, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)))
        probabilities.extend(dict(model=name,event_id=e,label=int(t),prediction=int(h),fraud_probability=float(s))
                             for e,t,h,s in zip(test.event_id,y,pred,scores))

        # ROC/PR ranking metrics at all thresholds; no threshold is optimized.
        fpr,tpr,rt = roc_curve(y,scores,pos_label=1,drop_intermediate=False)
        prec,rec,pt = precision_recall_curve(y,scores,pos_label=1)
        auc, ap = roc_auc_score(y,scores), average_precision_score(y,scores)
        ranking.append(dict(model=name,roc_auc=auc,average_precision=ap,n_test=len(y),fraud_prevalence=prior))
        roc_points.extend(dict(model=name,fpr=a,tpr=b,threshold=t) for a,b,t in zip(fpr,tpr,rt))
        # Last PR point has no finite decision threshold.
        pr_points.extend(dict(model=name,precision=a,recall=b,threshold=t) for a,b,t in zip(prec,rec,[*pt,np.nan]))
        ax_roc.plot(fpr,tpr,label=f"{name} ({auc:.3f})",color=COLORS[i],lw=2)
        ax_pr.step(rec,prec,where="post",label=f"{name} ({ap:.3f})",color=COLORS[i],lw=2)

        # Raw test confusion matrix, same color scale across all four panels.
        ax = cm_axes.ravel()[i]
        matrix = np.array([[tn,fp],[fn,tp]])
        im = ax.imshow(matrix,cmap="Blues",vmin=0,vmax=int((y==0).sum()))
        for r in range(2):
            for c in range(2):
                ax.text(c,r,str(matrix[r,c]),ha="center",va="center",fontsize=15,
                        color="white" if matrix[r,c] > (y==0).sum()/2 else "#17324d")
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Normal","Fraud"],yticklabels=["Normal","Fraud"],
               xlabel="Predicted class",ylabel="Actual class",title=name)

        # Read the CV scores of the selected grid candidate, not test scores.
        cv = pd.read_csv(ROOT/f"results/cv_model_{i+1}.csv")
        best = cv.loc[cv.rank_test_score == 1].iloc[0]
        folds = np.array([best[f"split{k}_test_score"] for k in range(5)],dtype=float)
        np.testing.assert_allclose([folds.mean(),folds.std(ddof=0)], [best.mean_test_score,best.std_test_score])
        assert np.isclose(best.mean_test_score,summary[i]["cv_f1"])
        cv_stats.append(dict(model=name,candidates=len(cv),mean_f1=folds.mean(),std_f1=folds.std(ddof=0),min_f1=folds.min(),max_f1=folds.max()))
        cv_folds.extend(dict(model=name,fold=k+1,fraud_f1=v) for k,v in enumerate(folds))

        if name == "Random Forest":
            rf = model.named_steps["clf"]
            importance = np.asarray(rf.feature_importances_)
            assert len(importance)==len(FEATURES) and np.isclose(importance.sum(),1)
            rf_df = pd.DataFrame({"feature":FEATURES,"mdi_importance":importance}).sort_values("mdi_importance",ascending=False)
            rf_df.insert(0,"rank",np.arange(1,len(rf_df)+1))
            rf_df.to_csv(OUT/"rf_feature_importance.csv",index=False)
            fig, ax = plt.subplots(figsize=(7.8,4.7))
            ordered = rf_df.iloc[::-1]
            ax.barh(ordered.feature.str.replace("_"," ",regex=False),ordered.mdi_importance*100,color="#279988")
            for j,v in enumerate(ordered.mdi_importance*100):
                ax.text(v+.25,j,f"{v:.1f}%",va="center",fontsize=8)
            ax.set(xlabel="Normalized mean decrease in impurity (%)",ylabel="Purchase feature (category)",title="Random Forest - fitted training feature importance")
            ax.set_xlim(0,max(ordered.mdi_importance*100)*1.24); ax.grid(axis="x",alpha=.2)
            save_fig(fig,"rf_feature_importance.png")

    ax_roc.plot([0,1],[0,1],color="#777",ls="--",lw=1,label="Random ranking (0.500)")
    ax_roc.set(xlabel="False positive rate (fraction)",ylabel="True positive rate / recall (fraction)",title="ROC - historical test (200 events)",xlim=(0,1.02),ylim=(0,1.03))
    ax_roc.grid(alpha=.2); ax_roc.legend(fontsize=8,loc="lower right"); save_fig(fig_roc,"roc_curves.png")
    ax_pr.axhline(prior,color="#777",ls="--",lw=1,label=f"Prevalence baseline ({prior:.3f})")
    ax_pr.set(xlabel="Recall (fraction)",ylabel="Precision (fraction)",title="Precision-recall - historical test (200 events)",xlim=(0,1.02),ylim=(0,1.03))
    ax_pr.grid(alpha=.2); ax_pr.legend(fontsize=8,loc="lower left"); save_fig(fig_pr,"precision_recall_curves.png")
    cm_fig.suptitle("Historical test confusion matrices: event counts (200 per model)",fontsize=13)
    save_fig(cm_fig,"test_confusion_matrices.png")

    cv_df = pd.DataFrame(cv_stats)
    folds_df = pd.DataFrame(cv_folds)
    fig,ax = plt.subplots(figsize=(7.7,4.4))
    positions=np.arange(len(names))
    ax.bar(positions,cv_df.mean_f1,yerr=cv_df.std_f1,capsize=5,color=COLORS,alpha=.72,width=.58)
    for i,name in enumerate(names):
        fold_scores=folds_df.loc[folds_df.model==name,"fraud_f1"]
        ax.scatter(i+np.linspace(-.19,.19,5),fold_scores,color="#223447",s=18,zorder=3)
        ax.text(i,min(1.055,cv_df.mean_f1.iloc[i]+cv_df.std_f1.iloc[i]+.024),
                f"{cv_df.mean_f1.iloc[i]:.3f}",ha="center",fontsize=9)
    ax.set(xticks=positions,xticklabels=["Logistic\nRegression","Decision\nTree","Random\nForest","RBF"],ylim=(0,1.10),
           xlabel="Classifier (category)",ylabel="Fraud F1 (unitless)",title="Training cross-validation - selected candidates")
    ax.grid(axis="y",alpha=.2); save_fig(fig,"cv_f1_comparison.png")
    for filename,rows in [("ranking_metrics.csv",ranking),("test_probabilities.csv",probabilities),
                          ("test_confusion_matrices.csv",matrices),("cv_summary.csv",cv_stats),
                          ("cv_fold_scores.csv",cv_folds),("roc_points.csv",roc_points),("pr_points.csv",pr_points)]:
        pd.DataFrame(rows).to_csv(OUT/filename,index=False)
    print("Stage 2 analysis completed: four frozen models, 200 shared test events.")
    print(pd.DataFrame(ranking).to_string(index=False))
    print("Verified original simulator class predictions and metrics; no refitting.")

if __name__ == "__main__":
    main()

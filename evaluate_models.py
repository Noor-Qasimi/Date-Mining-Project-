"""Join simulator predictions with labels by event_id after prediction is complete."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from common import ROOT, MODELS, FEATURES, load_split

OUT = ROOT / "results"
def metrics(d):
    y,p = d.label,d.prediction
    tn,fp,fn,tp = confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,p), precision=precision_score(y,p,zero_division=0),
                recall=recall_score(y,p,zero_division=0), f1=f1_score(y,p,zero_division=0),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp), n=len(d))

def read(folder, n):
    x = pd.read_json(folder / "outputs.json")
    y = pd.read_json(folder / "labels.json")
    assert len(x)==len(y)==n and x.event_id.is_unique and y.event_id.is_unique
    assert set(x.event_id)==set(y.event_id)
    d = x.merge(y,on="event_id",validate="one_to_one").sort_values("event_time_sh").reset_index(drop=True)
    assert set(d.prediction)<= {0,1} and set(d.label)=={0,1}
    assert d[FEATURES].notna().all().all()
    return d

def main():
    OUT.mkdir(exist_ok=True)
    rows,blocks,matches=[],[],[]
    base = {}
    for name,folder in MODELS.items():
        for split,n,path in [("test",200,folder/"test"),("stream",2700,folder)]:
            d=read(path,n)
            compare=d[["event_id","event_time_sh",*FEATURES,"label"]]
            if split=="test":
                pd.testing.assert_frame_equal(compare,load_split("test")[compare.columns],check_dtype=False)
            if split in base:
                pd.testing.assert_frame_equal(compare,base[split],check_dtype=False)
            else: base[split]=compare.copy()
            rows.append(dict(model=name,split=split,**metrics(d)))
            d.to_csv(OUT/f"{folder.name}_{split}_joined.csv",index=False)
            if split=="stream":
                for i in range(3):
                    blocks.append(dict(model=name,block=i+1,**metrics(d.iloc[i*900:(i+1)*900])))
                dup=d[d.duplicated(FEATURES,keep=False)]
                for _,g in dup.groupby(FEATURES):
                    if len(g)>1 and g.label.nunique()>1:
                        for _,r in g.iterrows(): matches.append(dict(model=name,event_id=r.event_id,event_time_sh=r.event_time_sh,label=r.label,prediction=r.prediction))
    m=pd.DataFrame(rows); b=pd.DataFrame(blocks)
    m.to_csv(OUT/"metrics.csv",index=False)
    b.to_csv(OUT/"block_metrics.csv",index=False)
    pivot=m.pivot(index="model",columns="split",values=["accuracy","precision","recall","f1"])
    pivot.columns=[f"{split}_{metric}" for metric,split in pivot.columns]
    pivot.to_csv(OUT/"comparison.csv")
    pd.DataFrame(matches).to_csv(OUT/"matched_profiles.csv",index=False)
    stream=base["stream"]
    trend_features={"purchase_count_24h":"Purchases (count)","mean_purchase_irr":"Mean amount (IRR)","mean_gap_minutes":"Mean gap (minutes)"}
    trend=stream.groupby(np.arange(len(stream))//100)[list(trend_features)].mean()
    trend.index=np.arange(100,2701,100); trend.index.name="event_index_end"
    trend.to_csv(OUT/"feature_trends.csv")
    stream.groupby(np.arange(len(stream))//900+1)[list(trend_features)].mean().to_csv(OUT/"block_feature_means.csv",index_label="block")
    fig,axes=plt.subplots(3,1,figsize=(8,7),sharex=True)
    for ax,(f,label) in zip(axes,trend_features.items()):
        ax.plot(trend.index,trend[f],marker="o",ms=3); ax.set_ylabel(label); ax.grid(alpha=.2)
        for x in [900,1800]: ax.axvline(x,color="gray",ls="--")
    axes[-1].set_xlabel("Event index (100-event means)"); fig.suptitle("Esfand purchase behavior"); fig.tight_layout(); fig.savefig(OUT/"feature_trends.png",dpi=160); plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(10,6)); axes=axes.ravel()
    for ax,(_,r) in zip(axes,m[m.split=="stream"].iterrows()):
        mat=np.array([[r.tn,r.fp],[r.fn,r.tp]])
        ax.imshow(mat,cmap="Blues",vmin=0,vmax=int(m[m.split=="stream"][["tn","fp","fn","tp"]].to_numpy().max()))
        for i in range(2):
            for j in range(2): ax.text(j,i,str(mat[i,j]),ha="center",va="center",color="white" if mat[i,j]>int(m[m.split=="stream"][["tn","fp","fn","tp"]].to_numpy().max())/2 else "black")
        ax.set(xticks=[0,1],yticks=[0,1],xlabel="Predicted class",ylabel="True class",title=r.model)
    axes[-1].axis("off"); fig.suptitle("Esfand confusion matrices: event counts (0 normal, 1 fraud)"); fig.tight_layout(); fig.savefig(OUT/"confusion_matrices.png",dpi=160); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,6),sharex=True)
    for ax,key in zip(axes.ravel(),["accuracy","precision","recall","f1"]):
        for name,g in b.groupby("model"): ax.plot(g.block,g[key],marker="o",label=name)
        ax.set(title=key.capitalize(),xticks=[1,2,3],ylim=(0,1.05),xlabel="900-event block (index)",ylabel="Metric (unitless)"); ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7); fig.suptitle("Performance across Esfand"); fig.tight_layout(); fig.savefig(OUT/"block_metrics.png",dpi=160); plt.close(fig)
    print(m.to_string(index=False))
    print("Validated all 10 outputs; identical inputs and labels across models.")
if __name__=="__main__": main()

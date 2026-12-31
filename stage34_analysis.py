"""Supplementary retrospective diagnostics for stages 3–4.

Frozen original models/outputs are read only. Alternative window sizes are fixed
before replay; their labels are used only after all causal decisions are made.
No model selection, refit, threshold tuning or replacement is performed.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from common import ROOT, MODELS, FEATURES, load_split, load_manifest

OUT = ROOT / "stage34_outputs"
WINDOWS = (100, 200, 400, 800)
ROLL = 300
RIDGE = .15
COLORS = ["#3973a8", "#db8840", "#279988", "#8559a2", "#2d3b4e"]
METRICS = ["accuracy","precision","recall","f1"]

def plot_save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT/name,dpi=190,bbox_inches="tight")
    plt.close(fig)

def read(folder, split="stream"):
    path = folder if split == "stream" else folder/"test"
    x=pd.read_json(path/"outputs.json"); y=pd.read_json(path/"labels.json")
    n=2700 if split=="stream" else 200
    assert len(x)==len(y)==n and x.event_id.is_unique and y.event_id.is_unique
    assert set(x.event_id)==set(y.event_id) and x.event_time_sh.is_monotonic_increasing
    d=x.merge(y,on="event_id",validate="one_to_one",sort=False)
    assert set(d.prediction)<= {0,1} and set(d.label)=={0,1}
    return d

def metrics(y,p):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),
                recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),
                fpr=fp/(fp+tn) if fp+tn else np.nan,
                fnr=fn/(fn+tp) if fn+tp else np.nan)

def score_one(train_log, prior_log, current_log, window, rate):
    """Match the original dynamic model mathematics with a configurable window.

    prior_log consists only of previous rows. Training fills the warm-up.
    The current row is not included in the reference or quantile.
    """
    past=prior_log[-window:]
    ref=np.concatenate((train_log[-(window-len(past)):],past),axis=0) if len(past)<window else past
    center=np.median(ref,axis=0)
    scale=np.maximum(1.4826*np.median(np.abs(ref-center),axis=0),.05)
    z=(ref-center)/scale
    covariance=np.cov(np.clip(z,-3,3),rowvar=False)+RIDGE*np.eye(len(FEATURES))
    precision=np.linalg.inv(covariance)
    past_scores=np.einsum("ij,jk,ik->i",z,precision,z)
    current=(current_log-center)/scale
    score=float(current@precision@current)
    threshold=float(np.quantile(past_scores,1-rate))
    return score,threshold,int(score>threshold)

def replay(train_log, values, rate, window):
    """Score only the current feature vector against the causal prefix."""
    history=[]
    records=[]
    for row in values:
        x=np.log1p(row)
        past=np.asarray(history[-window:],dtype=float).reshape(-1,len(FEATURES))
        records.append(score_one(train_log,past,x,window,rate))
        history.append(x)
    return np.asarray(records)

def main():
    OUT.mkdir(exist_ok=True)
    load_manifest(ROOT/"data")
    train=load_split("train"); train_log=np.log1p(train[FEATURES].to_numpy(dtype=float))
    rate=float(train.label.mean())
    old=pd.read_csv(ROOT/"results/metrics.csv").set_index(["model","split"])
    names=list(MODELS); static=names[:-1]
    streams={n:read(f) for n,f in MODELS.items()}
    tests={n:read(f,"test") for n,f in MODELS.items()}
    base=streams[names[0]]
    keys=["event_id","event_time_sh",*FEATURES,"label"]
    for name in names:
        pd.testing.assert_frame_equal(streams[name][keys],base[keys])
        pd.testing.assert_frame_equal(tests[name][keys],tests[names[0]][keys])
        for split,d in [("test",tests[name]),("stream",streams[name])]:
            m=metrics(d.label,d.prediction)
            np.testing.assert_allclose([m[k] for k in METRICS],old.loc[(name,split),METRICS].to_numpy(dtype=float))

    # 1. Metric change of fixed models in percentage points.
    deltas=[]
    for name in static:
        for key in METRICS:
            a=float(old.loc[(name,"test"),key]); b=float(old.loc[(name,"stream"),key])
            deltas.append(dict(model=name,metric=key,test_value=a,stream_value=b,delta_pp=100*(b-a)))
    delta=pd.DataFrame(deltas)
    delta.to_csv(OUT/"metric_deltas.csv",index=False)
    a=delta.pivot(index="model",columns="metric",values="delta_pp").loc[static,METRICS].to_numpy()
    fig,ax=plt.subplots(figsize=(8,3.8))
    im=ax.imshow(a,cmap="RdBu",vmin=-60,vmax=60,aspect="auto")
    for i in range(len(static)):
        for j in range(len(METRICS)):
            ax.text(j,i,f"{a[i,j]:+.1f}",ha="center",va="center",color="white" if abs(a[i,j])>35 else "#222",fontweight="bold")
    ax.set(xticks=range(4),xticklabels=[s.capitalize() for s in METRICS],yticks=range(4),yticklabels=static,
           xlabel="Metric (category)",ylabel="Classifier (category)",title="Historical test to Esfand: change in percentage points")
    fig.colorbar(im,ax=ax,label="Stream minus test (pp)"); plot_save(fig,"metric_deltas.png")

    # 2. Retrospective trailing-window evaluation, not accessible to live models.
    rolling=[]
    for name,d in streams.items():
        # A fixed 300-event interval, evaluated every 30 events, including its endpoint.
        for end in range(ROLL,len(d)+1,30):
            interval=d.iloc[end-ROLL:end]
            m=metrics(interval.label,interval.prediction)
            rolling.append(dict(model=name,start_event=end-ROLL+1,end_event=end,n=ROLL,**m))
    rolling=pd.DataFrame(rolling); rolling.to_csv(OUT/"rolling_metrics.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(10,6.6),sharex=True)
    for ax,key in zip(axes.ravel(),METRICS):
        for i,name in enumerate(names):
            g=rolling[rolling.model==name]
            ax.plot(g.end_event,g[key],label=name,color=COLORS[i],lw=2.2 if name=="Dynamic" else 1.2)
        for t in (900,1800): ax.axvline(t,ls="--",color="#888",lw=.8)
        ax.set(title=key.capitalize(),ylim=(0,1.03),xlabel="Ending event index",ylabel="Metric (unitless)"); ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.01),fontsize=8)
    fig.subplots_adjust(top=.85); fig.suptitle("Post-run trailing 300-event metrics",y=.92)
    fig.tight_layout(rect=(0,0,1,.85)); fig.savefig(OUT/"rolling_metrics.png",dpi=190,bbox_inches="tight"); plt.close(fig)

    # 3. FPR and FNR, with class-conditional denominators.
    errors=[]
    for name in names:
        for split,d in [("test",tests[name]),("stream",streams[name])]:
            m=metrics(d.label,d.prediction)
            errors.append(dict(model=name,split=split,**{k:m[k] for k in ["tn","fp","fn","tp","fpr","fnr"]}))
    err=pd.DataFrame(errors); err.to_csv(OUT/"error_rates.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(9,4.6))
    for ax,key,title in zip(axes,["fpr","fnr"],["False positive rate","False negative rate"]):
        yy=np.arange(len(names)); t=err[err.split=="test"].set_index("model").loc[names,key]*100
        s=err[err.split=="stream"].set_index("model").loc[names,key]*100
        ax.barh(yy-.17,t,height=.32,label="Historical test",color="#a9b9cf")
        ax.barh(yy+.17,s,height=.32,label="Esfand stream",color="#e08b48")
        ax.set(yticks=yy,yticklabels=names,xlabel="Rate (%)",ylabel="Classifier (category)",title=title,xlim=(0,100)); ax.invert_yaxis(); ax.grid(axis="x",alpha=.2)
        ax.legend(fontsize=8,loc="lower right")
    fig.suptitle("Historical test vs Esfand: class-conditional error rates"); plot_save(fig,"error_rates.png")

    # 4 and 5. Original 400-window score/threshold trace and independent sensitivity.
    # No label is passed into replay(); test/stream labels are used after each replay.
    sensitivity=[]; traces=[]
    values=base[FEATURES].to_numpy(dtype=float)
    tvalues=tests["Dynamic"][FEATURES].to_numpy(dtype=float)
    stored=streams["Dynamic"].prediction.to_numpy(); stored_test=tests["Dynamic"].prediction.to_numpy()
    for window in WINDOWS:
        trace=replay(train_log,values,rate,window)
        ttrace=replay(train_log,tvalues,rate,window)
        if window==400:
            np.testing.assert_array_equal(trace[:,2].astype(int),stored)
            np.testing.assert_array_equal(ttrace[:,2].astype(int),stored_test)
            pd.DataFrame({"event_id":base.event_id,"event_time_sh":base.event_time_sh,
                          "event_index":np.arange(1,len(base)+1),"score":trace[:,0],
                          "threshold":trace[:,1],"ratio":trace[:,0]/trace[:,1],
                          "prediction":stored,"label":base.label}).to_csv(OUT/"dynamic_score_trace.csv",index=False)
            official=trace.copy()
        for split,d,t in [("stream",base,trace),("test",tests["Dynamic"],ttrace)]:
            m=metrics(d.label,t[:,2].astype(int))
            sensitivity.append(dict(window=window,split=split,n=len(d),official=(window==400),**m))
            # Alternative predictions are separated from the official simulator JSON.
            traces.extend(dict(window=window,split=split,event_id=e,prediction=int(p),score=float(s),threshold=float(th))
                          for e,(s,th,p) in zip(d.event_id,t))
        print("Causal sensitivity replay completed:",window,flush=True)
    sens=pd.DataFrame(sensitivity); sens.to_csv(OUT/"window_sensitivity.csv",index=False)
    pd.DataFrame(traces).to_csv(OUT/"window_predictions.csv",index=False)
    fig,axes=plt.subplots(2,1,figsize=(10,6.4),sharex=True)
    ix=np.arange(1,len(base)+1)
    axes[0].plot(ix,official[:,0],color="#3973a8",lw=.65,alpha=.72,label="Current anomaly score")
    axes[0].plot(ix,official[:,1],color="#e28242",lw=1.5,label="Adaptive threshold (90.6th percentile)")
    axes[0].set_yscale("log"); axes[0].set(ylabel="Squared distance (unitless, log scale)",title="Official dynamic model: causal score and threshold")
    axes[0].legend(fontsize=8)
    ratio=official[:,0]/official[:,1]
    axes[1].plot(ix,ratio,color="#3973a8",lw=.65)
    axes[1].scatter(ix[stored==1],ratio[stored==1],s=7,color="#d96559",label="Predicted fraud")
    axes[1].axhline(1,color="#222",ls="--",label="Decision boundary")
    axes[1].set_yscale("log"); axes[1].set(xlabel="Event index",ylabel="Score / threshold (unitless, log scale)"); axes[1].legend(fontsize=8)
    for ax in axes:
        for p in (900,1800): ax.axvline(p,color="#888",ls=":",lw=.9)
        ax.grid(alpha=.17)
    plot_save(fig,"dynamic_score_threshold.png")
    fig,axes=plt.subplots(1,2,figsize=(9.2,4.1),sharey=True)
    for ax,split in zip(axes,["test","stream"]):
        d=sens[sens.split==split]
        for key,color,label in [("f1","#3973a8","F1"),("precision","#e28242","Precision"),("recall","#279988","Recall")]:
            ax.plot(d.window,d[key],marker="o",color=color,label=label)
        ax.axvline(400,ls="--",color="#444",label="Official window")
        ax.set(title="Historical test" if split=="test" else "Esfand stream",xlabel="Window size (events)",xticks=WINDOWS,ylim=(0,1.05)); ax.grid(alpha=.2)
    fig.suptitle("Dynamic window sensitivity (retrospective)"); axes[0].set_ylabel("Metric (unitless)"); axes[1].legend(fontsize=8,loc="lower right"); plot_save(fig,"window_sensitivity.png")

    # 6. Marginal feature drift relative to training. Fixed training scale only.
    # SMD = (block mean - training mean) / training population standard deviation.
    mean=train[FEATURES].mean(); sd=train[FEATURES].std(ddof=0)
    assert (sd>0).all()
    drift=[]
    for block in range(3):
        d=base.iloc[block*900:(block+1)*900]
        for f in FEATURES:
            drift.append(dict(block=block+1,feature=f,train_mean=mean[f],train_sd=sd[f],
                              block_mean=d[f].mean(),standardized_mean_shift=(d[f].mean()-mean[f])/sd[f]))
    drift=pd.DataFrame(drift); drift.to_csv(OUT/"feature_drift.csv",index=False)
    a=drift.pivot(index="feature",columns="block",values="standardized_mean_shift").loc[FEATURES,[1,2,3]].to_numpy()
    vmax=max(abs(a).max(),1)
    fig,ax=plt.subplots(figsize=(7.8,5.3))
    im=ax.imshow(a,cmap="RdBu_r",vmin=-vmax,vmax=vmax,aspect="auto")
    for i in range(10):
        for j in range(3):
            ax.text(j,i,f"{a[i,j]:+.2f}",ha="center",va="center",color="white" if abs(a[i,j])>.62*vmax else "#222")
    ax.set(xticks=range(3),xticklabels=["Events 1–900","901–1800","1801–2700"],
           yticks=range(10),yticklabels=[f.replace("_"," ") for f in FEATURES],xlabel="Esfand 900-event block",ylabel="Purchase feature (category)",title="Marginal drift relative to historical training")
    fig.colorbar(im,ax=ax,label="Shift in training SD units"); plot_save(fig,"feature_drift.png")

    # 7. Actual identical profiles and separate counterfactual context test.
    audit=json.loads((ROOT/"results/context_sensitivity.json").read_text())
    actual_ids=pd.read_csv(ROOT/"results/matched_profiles.csv").query("model == 'Dynamic'").event_id.tolist()
    context=[]
    assert len(actual_ids)==2
    ai=[int(base.index[base.event_id==event][0]) for event in actual_ids]
    np.testing.assert_array_equal(values[ai[0]],values[ai[1]])
    for i in ai:
        s,t,p=official[i]
        context.append(dict(experiment="actual identical-profile pair",event_id=base.iloc[i].event_id,
                        context=f"Actual prefix {i}",prior_events=i,score=s,threshold=t,ratio=s/t,prediction=int(p),label=int(base.iloc[i].label)))
    index=int(base.index[base.event_id==audit["sample_event_id"]][0])
    x=np.log1p(values[index])
    for key in ("early","late"):
        n=int(audit[f"{key}_history_events"]); assert n<=index
        prior=np.log1p(values[max(0,n-400):n])
        s,t,p=score_one(train_log,prior,x,400,rate)
        assert p==audit[f"prediction_{key}"]
        context.append(dict(experiment="counterfactual same-vector replay",event_id=audit["sample_event_id"],
                        context=f"{key.capitalize()} prefix {n}",prior_events=n,score=s,threshold=t,ratio=s/t,prediction=p,label=np.nan))
    c=pd.DataFrame(context); assert c.iloc[2].prediction!=c.iloc[3].prediction
    c.to_csv(OUT/"context_comparison.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(9.2,4.1),sharey=True)
    for ax,(experiment,g) in zip(axes,c.groupby("experiment",sort=False)):
        ax.bar(range(2),g.ratio,color=["#d96559" if p else "#279988" for p in g.prediction],width=.55)
        ax.axhline(1,color="#222",ls="--",lw=1.2,label="Fraud boundary")
        for i,r in enumerate(g.itertuples()): ax.text(i,r.ratio+.035,f"{r.ratio:.2f} | pred {r.prediction}",ha="center",fontsize=9)
        labs=[f"{r.event_id}\n{r.prior_events} prior events" for r in g.itertuples()]
        ax.set(xticks=range(2),xticklabels=labs,xlabel="Event / prior-history context",title="Actual identical pair" if experiment.startswith("actual") else "Counterfactual same vector")
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("Identical feature vectors: history and decisions"); axes[0].set_ylabel("Score / threshold (unitless)"); axes[0].set_ylim(0,max(1.25,c.ratio.max()*1.25))
    plot_save(fig,"context_comparison.png")
    print("Stages 3–4 diagnostics complete. Official 400-window decisions match all 2,900 saved predictions.")

if __name__=="__main__":
    main()

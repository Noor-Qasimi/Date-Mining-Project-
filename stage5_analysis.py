"""Post-run Stage 5 analyses, using frozen predictions and labels only for evaluation.

No training, predictions, tuning, or threshold/model selection occurs here.
Costs are hypothetical relative units, not financial estimates.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, FEATURES, MODELS, load_split
from evaluate_models import read, metrics

OUT = ROOT / "stage5_outputs"
FOCUS = ["purchase_count_24h", "mean_purchase_irr", "mean_gap_minutes"]
TITLES = ["Purchases per 24 h (count)", "Mean purchase (million IRR)", "Mean gap (min)"]
RATIOS = (1, 5, 10, 50, 100, 500)
COLORS = ["#3973a8", "#db8840", "#279988", "#8559a2", "#2d3b4e"]

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=190, bbox_inches="tight")
    plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True)
    names = list(MODELS)
    old = pd.read_csv(ROOT / "results/metrics.csv").set_index(["model", "split"])
    old_blocks = pd.read_csv(ROOT / "results/block_metrics.csv").set_index(["model", "block"])
    streams = {}
    keys = ["event_id", "event_time_sh", *FEATURES, "label"]
    for name, folder in MODELS.items():
        for split, path, n in [("test", folder / "test", 200), ("stream", folder, 2700)]:
            d = read(path, n)
            m = metrics(d)
            np.testing.assert_allclose(list(m.values()), old.loc[(name, split), list(m)].astype(float))
            if split == "stream":
                streams[name] = d
    base = streams[names[0]]
    block_rows = []
    for name, d in streams.items():
        pd.testing.assert_frame_equal(d[keys], base[keys])
        for i in range(3):
            part = d.iloc[900*i:900*(i+1)]
            m = metrics(part)
            np.testing.assert_allclose(list(m.values()), old_blocks.loc[(name, i+1), list(m)].astype(float))
            block_rows.append(dict(model=name, block=i+1, start_event=900*i+1, end_event=900*(i+1),
                **m, n_normal=m["tn"]+m["fp"], n_fraud=m["fn"]+m["tp"],
                fpr=m["fp"]/(m["tn"]+m["fp"]), fnr=m["fn"]/(m["fn"]+m["tp"])))
    rates = pd.DataFrame(block_rows)
    rates.to_csv(OUT / "block_error_rates.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, metric in zip(axes, ["fpr", "fnr"]):
        for name, color in zip(names, COLORS):
            g = rates[rates.model == name]
            ax.plot(g.block, g[metric]*100, marker="o", label=name, color=color)
        ax.set(xticks=[1,2,3], xlabel="900-event block (index)", ylabel="Rate (%)", title=metric.upper(), ylim=(0,100))
        ax.grid(alpha=.22)
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Esfand false-alert and missed-fraud rates by block")
    save(fig, "block_error_rates.png")

    # Aligned intervals, independent y-axes and explicit units, no misleading double axes.
    behavior = base.groupby(np.arange(len(base))//900+1)[FOCUS].mean()
    behavior.index.name = "block"
    behavior.to_csv(OUT / "behavior_by_block.csv")
    fig, axes = plt.subplots(5, 1, figsize=(8.5, 9.2), sharex=True)
    for i, (f, title) in enumerate(zip(FOCUS, TITLES)):
        v = behavior[f]/(1e6 if i==1 else 1)
        axes[i].plot(v.index, v, color="#3973a8", marker="o")
        axes[i].set_ylabel(title, fontsize=9)
    for ax, metric in zip(axes[3:], ["fpr", "fnr"]):
        for name, color in zip(["Random Forest", "Logistic Regression", "Dynamic"], [COLORS[2], COLORS[0], COLORS[4]]):
            g = rates[rates.model==name]
            ax.plot(g.block, 100*g[metric], color=color, marker="o", label=name)
        ax.set(ylabel=metric.upper()+" (%)", ylim=(0,100))
    axes[3].legend(fontsize=8, ncol=3, loc="upper left")
    for ax in axes: ax.grid(alpha=.22)
    axes[-1].set(xticks=[1,2,3], xlabel="Aligned consecutive 900-event blocks")
    fig.suptitle("Purchase behavior and classifier errors in aligned intervals")
    save(fig, "behavior_and_errors.png")

    # Class-conditional descriptive statistics for every feature; labels accessed after run.
    train = load_split("train")
    rows = []
    for block, d in [(0, train), *[(i+1, base.iloc[i*900:(i+1)*900]) for i in range(3)]]:
        for label in [0,1]:
            g = d[d.label==label]
            for f in FEATURES:
                rows.append(dict(block=block, label=label, feature=f, n=len(g), mean=g[f].mean(),
                    median=g[f].median(), sd=g[f].std(ddof=1), q25=g[f].quantile(.25), q75=g[f].quantile(.75)))
    stats = pd.DataFrame(rows)
    stats.to_csv(OUT / "class_feature_statistics.csv", index=False)
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.8), sharex=True)
    for i, (ax, f, title) in enumerate(zip(axes, FOCUS, TITLES)):
        for label,color in [(0,"#3973a8"),(1,"#d96559")]:
            g = stats[(stats.label==label)&(stats.feature==f)].set_index("block")
            scale = 1e6 if i==1 else 1
            ax.plot(g.index, g["median"]/scale, marker="o", color=color, label="Normal" if label==0 else "Fraud")
            ax.fill_between(g.index, g.q25/scale, g.q75/scale, alpha=.13, color=color)
        ax.set(ylabel=title); ax.grid(alpha=.22)
    axes[0].legend(fontsize=9)
    axes[-1].set(xticks=[0,1,2,3], xticklabels=["Historical train","Esfand 1","Esfand 2","Esfand 3"], xlabel="Training / Esfand interval (category)")
    fig.suptitle("Class-wise purchase behavior: medians and interquartile ranges")
    save(fig, "class_feature_trends.png")

    # Relative unit costs: one FP costs 1; one FN costs the specified ratio.
    # Ranking is retrospective, not a basis for refitting/choosing parameters.
    rows = []
    for ratio in RATIOS:
        for name in names:
            r = old.loc[(name,"stream")]
            rows.append(dict(fn_to_fp_cost=ratio, model=name, fp=int(r.fp), fn=int(r.fn),
                             total_cost=int(r.fp+ratio*r.fn)))
    costs = pd.DataFrame(rows)
    costs.to_csv(OUT / "hypothetical_costs.csv", index=False)
    fig, ax = plt.subplots(figsize=(8,4.7))
    for name,color in zip(names,COLORS):
        g=costs[costs.model==name]
        ax.plot(g.fn_to_fp_cost,g.total_cost,marker="o",color=color,label=name)
    ax.set(xscale="log",yscale="log",xlabel="Hypothetical FN / FP unit-cost ratio (unitless)",ylabel="Total relative cost (arbitrary units)",
           title="Retrospective hypothetical error cost",
           xticks=RATIOS,xticklabels=[str(x) for x in RATIOS])
    ax.legend(fontsize=8); ax.grid(alpha=.22)
    save(fig, "hypothetical_costs.png")
    print("Stage 5: validated all frozen overall/block metrics; generated 4 plots and 4 CSV tables.")
    print(costs.loc[costs.groupby("fn_to_fp_cost").total_cost.idxmin()].to_string(index=False))

if __name__ == "__main__":
    main()

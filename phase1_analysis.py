from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "phase1_outputs"
FEATURES = [
    "purchase_count_24h",
    "distinct_merchants_24h",
    "total_spend_irr",
    "mean_purchase_irr",
    "smallest_purchase_irr",
    "largest_purchase_irr",
    "purchase_span_minutes",
    "mean_gap_minutes",
    "shortest_gap_minutes",
    "longest_gap_minutes",
]
PAIRS = [
    ("purchase_count_24h", "distinct_merchants_24h"),
    ("purchase_count_24h", "mean_gap_minutes"),
    ("mean_purchase_irr", "largest_purchase_irr"),
    ("mean_purchase_irr", "purchase_span_minutes"),
]
HIST_FEATURES = [
    ("purchase_count_24h", "Purchase count in 24 hours (count)"),
    ("mean_purchase_irr", "Mean purchase amount (IRR)"),
    ("mean_gap_minutes", "Mean gap between purchases (minutes)"),
]

def unit(feature):
    if feature.endswith("_irr"):
        return " (IRR)"
    if feature.endswith("_minutes"):
        return " (minutes)"
    return " (count)"

def main():
    train_x_path = DATA / "train_features.csv"
    train_y_path = DATA / "train_labels.csv"
    if not train_x_path.exists() or not train_y_path.exists():
        raise FileNotFoundError(
            "Training CSV files were not found. Run `python phase1.py` first "
            "and make sure the data folder is beside this script."
        )

    x = pd.read_csv(train_x_path)
    y = pd.read_csv(train_y_path)

    if "event_id" not in x.columns or "event_id" not in y.columns:
        raise ValueError("Both training CSV files must contain event_id.")
    if "label" not in y.columns:
        raise ValueError("train_labels.csv must contain a `label` column.")

    data = x.merge(y[["event_id", "label"]], on="event_id", validate="one_to_one")
    if "event_time_sh" in data.columns:
        data = data.sort_values("event_time_sh").reset_index(drop=True)

    missing = [c for c in FEATURES if c not in data.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")

    OUT.mkdir(exist_ok=True)
    data["label"] = pd.to_numeric(data["label"], errors="raise").astype(int)
    classes = sorted(data["label"].unique())
    if len(classes) != 2:
        print(f"Warning: expected two classes; found labels {classes}")

    # 1. Scatter plots and Pearson correlations, with the first feature on x.
    # Remove obsolete scatter files from the previous reversed-axis version.
    for col_x, col_y in PAIRS:
        (OUT / f"scatter_{col_y}_vs_{col_x}.png").unlink(missing_ok=True)
    corr_rows = []
    for col_x, col_y in PAIRS:
        fig, ax = plt.subplots(figsize=(7, 5))
        for cls in classes:
            part = data[data["label"] == cls]
            ax.scatter(part[col_x], part[col_y], alpha=0.55, s=18, label="Normal (0)" if cls == 0 else "Fraud (1)")
        corr = data[[col_x, col_y]].corr(method="pearson").iloc[0, 1]
        corr_rows.append({"feature_x": col_x, "feature_y": col_y, "pearson_r": corr})
        ax.set_xlabel(col_x.replace("_", " ") + unit(col_x))
        ax.set_ylabel(col_y.replace("_", " ") + unit(col_y))
        ax.set_title(f"{col_y.replace(chr(95), chr(32))} vs {col_x.replace(chr(95), chr(32))}\nPearson r = {corr:.3f}")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(OUT / f"scatter_{col_x}_vs_{col_y}.png", dpi=160)
        plt.close(fig)
    pd.DataFrame(corr_rows).to_csv(OUT / "pearson_correlations.csv", index=False)

    # 2. Feature ranges and descriptive statistics
    stats = data[FEATURES].describe().T
    stats["range"] = stats["max"] - stats["min"]
    stats.to_csv(OUT / "feature_ranges.csv")

    # 3. Shared-bin raw and normalized histograms, plus numeric overlap.
    # Percentages are within each class, not percentages of the full dataset.
    overlap_rows, bin_rows = [], []
    for feature, title in HIST_FEATURES:
        values = data[feature].dropna()
        bins = np.histogram_bin_edges(values, bins="auto")
        hist = {}
        for cls in classes:
            vals = data.loc[data["label"] == cls, feature].dropna()
            counts, _ = np.histogram(vals, bins=bins)
            hist[cls] = counts / len(vals)
        for normalized in (False, True):
            fig, ax = plt.subplots(figsize=(7, 5))
            for cls in classes:
                vals = data.loc[data["label"] == cls, feature].dropna()
                weights = np.full(len(vals), 100.0 / len(vals)) if normalized else None
                ax.hist(vals, bins=bins, weights=weights, alpha=.53,
                        label=f"{'Normal' if cls == 0 else 'Fraud'} (n={len(vals)})",
                        color="#258b9c" if cls == 0 else "#e08243")
            ax.set_xlabel(title)
            ax.set_ylabel("Percentage within class (%)" if normalized else "Frequency (count)")
            ax.set_title(("Normalized distribution" if normalized else "Raw frequency") + f"\n{title}")
            ax.legend()
            ax.grid(axis="y", alpha=.2)
            fig.tight_layout()
            prefix = "hist_normalized_" if normalized else "hist_"
            fig.savefig(OUT / f"{prefix}{feature}.png", dpi=180)
            plt.close(fig)
        normal = data.loc[data["label"] == 0, feature].dropna()
        fraud = data.loc[data["label"] == 1, feature].dropna()
        overlap = float(np.minimum(hist[0], hist[1]).sum())
        overlap_rows.append({
            "feature": feature,
            "range_overlap_min": max(normal.min(), fraud.min()),
            "range_overlap_max": min(normal.max(), fraud.max()),
            "histogram_overlap_coefficient": overlap,
            "shared_bin_count": len(bins)-1,
        })
        for i in range(len(bins)-1):
            bin_rows.append({"feature": feature, "bin_left": bins[i], "bin_right": bins[i+1],
                             "normal_proportion": hist[0][i], "fraud_proportion": hist[1][i]})
    pd.DataFrame(overlap_rows).to_csv(OUT / "histogram_overlap.csv", index=False)
    pd.DataFrame(bin_rows).to_csv(OUT / "histogram_bin_proportions.csv", index=False)

    # 4. Train-only preprocessing and PCA
    # This script uses the training set only, so imputer/scaler/PCA are fit here.
    X = data[FEATURES].apply(pd.to_numeric, errors="coerce")
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)
    pca = PCA(n_components=3, random_state=42)
    pcs = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame(pcs, columns=["PC1", "PC2", "PC3"])
    pca_df["event_id"] = data["event_id"].to_numpy()
    pca_df["label"] = data["label"].to_numpy()
    pca_df.to_csv(OUT / "pca_coordinates.csv", index=False)
    # Quantify class centers and sample standard deviations (ddof=1).
    class_stats = []
    for cls in classes:
        part = pca_df.loc[pca_df["label"] == cls]
        for pc in ("PC1", "PC2", "PC3"):
            class_stats.append({"label": cls, "component": pc, "count": len(part),
                                "mean": part[pc].mean(), "std": part[pc].std(ddof=1)})
    pd.DataFrame(class_stats).to_csv(OUT / "pca_class_statistics.csv", index=False)
    pd.DataFrame({
        "component": ["PC1", "PC2", "PC3"],
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_),
    }).to_csv(OUT / "pca_variance.csv", index=False)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    for cls in classes:
        part = pca_df[pca_df["label"] == cls]
        ax.scatter(part["PC1"], part["PC2"], part["PC3"],
                   alpha=0.6, s=20, label="Normal (0)" if cls == 0 else "Fraud (1)")
    ax.set_xlabel("PC1 (unitless)")
    ax.set_ylabel("PC2 (unitless)")
    ax.set_zlabel("PC3 (unitless)")
    ax.set_title("PCA: first three principal components")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "pca_3d.png", dpi=180)
    plt.close(fig)

    print("Phase 1 analysis completed successfully.")
    print(f"Rows analyzed: {len(data)}")
    print(f"Outputs saved in: {OUT}")
    print("\nGenerated files:")
    for path in sorted(OUT.iterdir()):
        print(f" - {path.name}")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, Birch, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RS = 42
DATA_PATH = "./data/diabetes_dataset.csv"
OUT_DIR = "./figures/clustering/clustering_clinical_8000_42"
OUT_DIR_CSV = "./results/clustering/clustering_clinical_8000_42"
TARGET = "diagnosed_diabetes"

LEAK_ALWAYS = [TARGET, "diabetes_stage", "diabetes_risk_score"]

MARKERS = ["glucose_fasting", "glucose_postprandial", "hba1c", "insulin_level"]
USE_MARKERS = False

BIN_COLS = ["family_history_diabetes", "hypertension_history", "cardiovascular_history"]
CAT_COLS = [
    "gender",
    "ethnicity",
    "education_level",
    "income_level",
    "employment_status",
    "smoking_status",
]
NUM_COLS = [
    "age",
    "alcohol_consumption_per_week",
    "physical_activity_minutes_per_week",
    "diet_score",
    "sleep_hours_per_day",
    "screen_time_hours_per_day",
    "bmi",
    "waist_to_hip_ratio",
    "systolic_bp",
    "diastolic_bp",
    "heart_rate",
    "cholesterol_total",
    "hdl_cholesterol",
    "ldl_cholesterol",
    "triglycerides",
]

CLINICAL_COLS = [
    "age",
    "bmi",
    "waist_to_hip_ratio",
    "systolic_bp",
    "diastolic_bp",
    "heart_rate",
    "cholesterol_total",
    "hdl_cholesterol",
    "ldl_cholesterol",
    "triglycerides",
]

LIFESTYLE_COLS = [
    "alcohol_consumption_per_week",
    "physical_activity_minutes_per_week",
    "diet_score",
    "sleep_hours_per_day",
    "screen_time_hours_per_day",
]

FEATURE_SETS = {
    "all": NUM_COLS + BIN_COLS + CAT_COLS,
    "clinical": CLINICAL_COLS,
    "lifestyle": LIFESTYLE_COLS,
    "clinical + lifestyle": CLINICAL_COLS + LIFESTYLE_COLS,
}

FEATURE_SET = "clinical"

CAT_PROFILE = ["diabetes_stage", "gender", "smoking_status", "income_level"]

N_SAMPLE = 8000
K_RANGE = range(2,11)
K_FINAL = 4
BIRCH_THRESHOLD = 2.0
RUN_COMPARISON = True

# ----------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------

def load_data(drop_duplicates = True):
    df = pd.read_csv(DATA_PATH)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df

def get_features(df):
    "Return only the features that enter in the cluster"
    cols = FEATURE_SETS[FEATURE_SET] + (MARKERS if USE_MARKERS else [])
    assert not set(cols) & set(LEAK_ALWAYS), "Some features are leakage variables"
    return df[cols]


def build_preprocessor(X):
    "Scale numeric columns, one-hot encode categorical ones, keep binary ones."
    num_cols = [c for c in X.columns if c not in CAT_COLS + BIN_COLS]
    bin_cols = [c for c in BIN_COLS if c in X.columns]
    cat_cols = [c for c in CAT_COLS if c in X.columns]
    transformers: list[tuple] = [("num", StandardScaler(), num_cols)]
    if bin_cols:
        transformers.append(("bin", "passthrough", bin_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), cat_cols)
        )
    return ColumnTransformer(transformers, sparse_threshold=0), num_cols


# ----------------------------------------------------------------------------
# CLUSTERING TENDENCY (Hopkins)
# ----------------------------------------------------------------------------

def hopkins_statistic(X, m=None, seed = RS):
    """Hopkins statistic: H = sum(u) / (sum(u) + sum(w)).
    u: distance from random uniform points (in the data bounding box) to the nearest
       real point.
    w: distance from randomly chosen real points to their nearest other real point.
    H ~ 0.5: data look uniformly distributed; H close to 1: data look clustered."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    m = m or max(1, int(0.1 * n))
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    real = X[rng.choice(n, size=m, replace=False)]
    w = nn.kneighbors(real, n_neighbors = 2)[0][:, 1]  # distance to nearest other real point
    synthetic = rng.uniform(X.min(axis=0), X.max(axis=0), size=(m, d))
    u = nn.kneighbors(synthetic, n_neighbors = 1)[0][:, 0]  # distance to nearest real point
    return float(u.sum() / (u.sum() + w.sum()))

# ----------------------------------------------------------------------------
# METRICS
# ----------------------------------------------------------------------------

def sweep_k(X, y, ks = K_RANGE):
    "Try KMeans, GMM, Birch and AgglomerativeClustering for different K and return the metrics"
    rows = []
    for k in ks:
        models = {
            "K-Means": KMeans(n_clusters = k, init= "k-means++", n_init = 10, random_state = 42),
            "GMM": GaussianMixture(n_components = k, covariance_type = "full",reg_covar=1e-4, random_state = 42),
            "Birch": Birch(n_clusters = k, threshold = BIRCH_THRESHOLD),
            "Agglomerative": AgglomerativeClustering(n_clusters = k, linkage = "ward")
        }
        for name, model in models.items():
            labels = model.fit_predict(X)
            row = {"Model": name, "k": k, **evaluate(X,labels,y)}
            row["Inertia"] = model.inertia_ if name == "K-Means" else np.nan
            row["BIC"] = model.bic(X) if name == "GMM" else np.nan
            rows.append(row)
        print(f" k={k} done")
    return pd.DataFrame(rows)


def dbscan_grid(X, y, min_samples_list=(10, 30), quantiles=(0.5, 0.75, 0.9, 0.95, 0.99)):
    "Try DBSCAN with eps taken from percentiles of the k-distance curve, so the grid adapts to the number of dimensions, and return the metrics."
    rows = []
    for min_samples in min_samples_list:
        dist, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
        for q, eps in zip(quantiles, np.quantile(dist[:, -1], quantiles)):
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
            row = {
                "Model": "DBSCAN",
                "eps": round(float(eps), 2),
                "min_samples": min_samples,
                "eps_percentile": q,
                **evaluate(X, labels, y),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def stability_check(X, labels_full, k=K_FINAL, n_rep=5, frac=0.5):
    "ARI between the full-data clustering and clusterings fitted on random subsets."
    aris = []
    for r in range(n_rep):
        rng = np.random.default_rng(r)
        sub = rng.choice(len(X), size=int(len(X) * frac), replace=False)
        km_sub = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=r).fit(X[sub])
        aris.append(adjusted_rand_score(labels_full, km_sub.predict(X)))
    print(f"Stability ARI (fit on {frac:.0%}, predict all): "
          f"mean={np.mean(aris):.3f}, min={np.min(aris):.3f}")
    return aris


def evaluate(X, labels, y):
    "Internal and External metrics for clustering evaluation, DBSCAN(-1) is not evaluated"
    mask = labels != -1
    n_clusters = len(np.unique(labels[mask]))
    res = {"n_clusters": n_clusters, "noise_%": round((~mask).mean() * 100, 2)}
    if n_clusters > 1:
        res["Silhouette"] = round(silhouette_score(X[mask], labels[mask]), 3)
        res["Calinski-Harabasz"] = round(calinski_harabasz_score(X[mask], labels[mask]), 1)
        res["Davies-Bouldin"] = round(davies_bouldin_score(X[mask], labels[mask]), 3)
    else:
        res["Silhouette"] = res["Calinski-Harabasz"] = res["Davies-Bouldin"] = np.nan

    res["ARI"] = adjusted_rand_score(y, labels)
    res["MI"] = round(mutual_info_score(y, labels), 3)
    res["V_measure"] = round(v_measure_score(y, labels), 3)
    return res


# ----------------------------------------------------------------------------
# FIGURES
# ----------------------------------------------------------------------------

def plot_sweep(sweep):
    _, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, g in sweep.groupby("Model"):
        axes[0].plot(g["k"], g["Silhouette"],marker = "o", label=name)
        axes[1].plot(g["k"], g["Davies-Bouldin"],marker = "o", label=name)
    axes[0].set(title="Silhouette (the higher the better)", xlabel="k")
    axes[1].set(title="Davies-Bouldin (the lower the better)", xlabel="k")
    axes[0].legend()
    km = sweep[sweep["Model"] == "K-Means"]
    axes[2].plot(km["k"], km["Inertia"], marker = "o", color= "k")
    axes[2].set(title="K-Means: Inertia (elbow)", xlabel="k")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/01_sweep.png", dpi=150)
    plt.close()

def plot_kdistance(X, min_samples = 10):
    "Plot the k-distance graph for DBSCAN"
    dist, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
    plt.figure(figsize=(6,4))
    plt.plot(np.sort(dist[:,-1]))
    plt.title(f"DBSCAN: k-distance graph (min_samples={min_samples})")
    plt.ylabel("Distance to the nearest neighbor")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/02_kdistance.png", dpi=150)
    plt.close()


def plot_prevalence(profile, global_prev):
    "Plot the prevalence of diabetes in different profiles"
    _, ax = plt.subplots(figsize=(7,4))
    ax.bar(profile.index.astype(str), profile["diabetes_%"], color= "tab:blue")
    ax.axhline(global_prev, color="red", ls="--", label=f"Global prevalence({global_prev:.2f}%)")
    ax.set(title="Diabetes prevalence by profile", xlabel="Cluster", ylabel="Diagnosed (%)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/03_prevalence.png", dpi=150)
    plt.close()

def plot_heatmap(df, labels, cols):
    "Plot a heatmap of the mean values of the features in each cluster"
    means = df[cols].groupby(labels).mean()
    z = ((means - df[cols].mean())/ df[cols].std()).T
    fig, ax = plt.subplots(figsize=(1.0 * z.shape[1] + 4, 0.35 * z.shape[0] + 2))
    im = ax.imshow(z.values, cmap = "RdBu_r", vmin= -1.5, vmax= 1.5, aspect="auto")
    ax.set_xticks(range(z.shape[1]), [str(c) for c in z.columns])
    ax.set_yticks(range(z.shape[0]), z.index)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, f"{z.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set(title="Cluster profile (z-score)", xlabel="Cluster")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/04_heatmap.png", dpi=150)
    plt.close()


def plot_clusters_scatter(df, labels, pairs=None, n_points=5000):
    "Scatter plots of the clusters in pairs of original variables.Big X markers are the cluster centroids; the legend shows the diabetes prevalence."
    if pairs is None:
        pairs = [
            ("age", "bmi"),
            ("bmi", "triglycerides"),
            ("age", "ldl_cholesterol"),
            ("systolic_bp", "cholesterol_total"),
        ]
    rng = np.random.default_rng(RS)
    idx = rng.choice(len(df), size=min(n_points, len(df)), replace=False)
    d = df.assign(cluster=labels)
    sample = d.iloc[idx]
    prev = d.groupby("cluster")[TARGET].mean() * 100
    cmap = plt.get_cmap("tab10")

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (xv, yv) in zip(axes.ravel(), pairs):
        for c, g in sample.groupby("cluster"):
            ax.scatter(g[xv], g[yv], s=6, alpha=0.35, color=cmap(c),
                       label=f"Cluster {c} ({prev[c]:.1f} % diabetes)")
        cent = d.groupby("cluster")[[xv, yv]].mean()
        ax.scatter(cent[xv], cent[yv], marker="X", s=220, edgecolors="black",
                   c=[cmap(c) for c in cent.index])
        ax.set(xlabel=xv, ylabel=yv)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, markerscale=3)
    fig.suptitle(f"K-means (k={d['cluster'].nunique()}) clusters on original variables "
                 f"({len(sample)} random points)")
    plt.tight_layout(rect=(0, 0.07, 1, 0.97))
    plt.savefig(f"{OUT_DIR}/05_clusters_scatter.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# CLUSTER PROFILE
# ----------------------------------------------------------------------------

def profile_clusters(df, labels):
    "Summary table by cluster. It is used the original values and also includes the variables that were not used in the clustering (leakage variables)"
    d = df.copy()
    d["cluster"] = labels
    g = d.groupby("cluster")
    num_cols = [c for c in df.select_dtypes("number").columns
                if c not in BIN_COLS + [TARGET]]
    profile = pd.DataFrame({"n": g.size()})
    profile["pct_total"] = profile["n"] / len(d)*100
    profile["diabetes_%"] = g[TARGET].mean() * 100
    profile = profile.join(g[num_cols].mean())
    profile = profile.join((g[BIN_COLS].mean() * 100).add_suffix("_%"))
    return profile, num_cols


def print_categorical(df, labels):
    "Print the distribution of categorical variables by cluster"
    labels_s = pd.Series(labels, index=df.index, name="cluster")
    for c in CAT_PROFILE:
       if c in df.columns:
           tab = pd.crosstab(labels_s, df[c], normalize="index") * 100
           print(f"\n% of {c} distribution by cluster")
           print(tab.round(1))

# ----------------------------------------------------------------------------
# COMPARISON OF CONFIGURATIONS
# ----------------------------------------------------------------------------

def run_config(df, y, cols, k, seed=RS):
    "Fit K-means on a given set of columns and return metrics + prevalence range."
    X_raw = df[cols]
    pre, _ = build_preprocessor(X_raw)
    X = np.asarray(pre.fit_transform(X_raw))
    labels = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit_predict(X)

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=min(N_SAMPLE, len(df)), replace=False)
    m = evaluate(X[idx], labels[idx], y[idx])

    prev = pd.Series(y).groupby(labels).mean() * 100
    return {
        "k": k,
        "n_vars": len(cols),
        "Silhouette": m["Silhouette"],
        "Davies-Bouldin": m["Davies-Bouldin"],
        "ARI": m["ARI"],
        "MI": m["MI"],
        "V_measure": m["V_measure"],
        "prev_min_%": round(prev.min(), 1),
        "prev_max_%": round(prev.max(), 1),
        "prev_range_pp": round(prev.max() - prev.min(), 1),
        "min_cluster_%": round(np.bincount(labels).min() / len(df) * 100, 1),
    }


def compare_configs(df, y, ks=(3, 4, 5)):
    configs = {
        "all": FEATURE_SETS["all"],
        "clinical": FEATURE_SETS["clinical"],
        "lifestyle": FEATURE_SETS["lifestyle"],
        "clinical + lifestyle": FEATURE_SETS["clinical"]+ FEATURE_SETS["lifestyle"],
        "all + markers": FEATURE_SETS["all"] + MARKERS,
        "clinical + markers": FEATURE_SETS["clinical"] + MARKERS,
        "lifestyle + markers": FEATURE_SETS["lifestyle"] + MARKERS,
        "clinical + lifestyle + markers": FEATURE_SETS["clinical"] + FEATURE_SETS["lifestyle"] + MARKERS,
    }
    rows = []
    for name, cols in configs.items():
        for k in ks:
            rows.append({"config": name, **run_config(df, y, cols, k)})
            print(f" {name}, k={k} done")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)

    # 1. Data
    df = load_data(True)
    y = df[TARGET].astype(int).to_numpy()
    X_raw = get_features(df)
    pre, _ = build_preprocessor(X_raw)
    X = np.asarray(pre.fit_transform(X_raw))
    print(f"Rows: {len(df)} | feature set: {FEATURE_SET} | markers: {USE_MARKERS}")
    print(f"Input variables: {X_raw.shape[1]} -> {X.shape[1]} after one-hot")
    print(f"Global diabetes prevalence: {y.mean() * 100:.2f} %")

    # 2. Sample for the sweeps
    rng = np.random.default_rng(RS)
    idx = rng.choice(len(df), size=min(N_SAMPLE, len(df)), replace=False)
    X_s, y_s = X[idx], y[idx]

    # 3. Cluster tendency
    print(f"Hopkins statistic (sample of {len(X_s)} rows): {hopkins_statistic(X_s):.3f}")

    # 4. Sweep of algorithms and k
    print("\nSweep of k...")
    sweep = sweep_k(X_s, y_s)
    sweep.to_csv(f"{OUT_DIR_CSV}/sweep_k.csv", index=False)
    sweep[sweep["k"] == K_FINAL][
        ["Model", "Silhouette", "Calinski-Harabasz", "Davies-Bouldin", "ARI","MI", "V_measure"]
    ].to_csv(f"{OUT_DIR_CSV}/table_models_k{K_FINAL}.csv", index=False)
    print(sweep.round(3).to_string(index=False))
    plot_sweep(sweep)

    print("\nDBSCAN...")
    plot_kdistance(X_s)
    db = dbscan_grid(X_s, y_s)
    db.to_csv(f"{OUT_DIR_CSV}/dbscan_grid.csv", index=False)
    print(db.round(3).to_string(index=False))

    # 5. Final model (change K_FINAL / the model according to the sweep)
    km = KMeans(n_clusters=K_FINAL, init="k-means++", n_init=10, random_state=RS).fit(X)
    labels = km.labels_
    print(f"\nFinal Model: K-means with k={K_FINAL}")
    print(pd.Series(evaluate(X_s, labels[idx], y_s)).round(3))
    stability_check(X, labels)

    # 6. Profiling
    profile, num_all = profile_clusters(df, labels)
    profile.to_csv(f"{OUT_DIR_CSV}/profile_clusters.csv", index=False)
    print("\nCluster profile:")
    print(profile.round(2).T)
    print_categorical(df, labels)

    # 7. Figures
    heat_cols = num_all + BIN_COLS
    plot_prevalence(profile, y.mean() * 100)
    plot_heatmap(df, labels, heat_cols)
    plot_clusters_scatter(df, labels)

    # 8. Comparison of feature sets / markers
    if RUN_COMPARISON:
        print("\nComparing configurations...")
        comparison = compare_configs(df, y)
        comparison.to_csv(f"{OUT_DIR_CSV}/comparison_configs.csv", index=False)
        print(comparison.to_string(index=False))

    print(f"\nTables and figures saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()

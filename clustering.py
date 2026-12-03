import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, Birch, AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RS = 123
DATA_PATH = "./data/diabetes_dataset.csv"
OUT_DIR = "./figures"
TARGET = "diagnosed_diabetes"

LEAK_ALWAYS = [TARGET, "diabetes_stage", "diabetes_risk_score"]

MARKERS = ["glucose_fasting", "glucose_postprandial", "hba1c", "insulin_level"]
USE_MARKERS = False

BIN_COLS = ["family_history_diabetes", "hypertension_history", "cardiovascular_history"]
CAT_COLS = ["gender", "ethnicity","education_level","income_level","employment_status","smoking_status"]
CAT_PROFILE = ["diabetes_stage", "gender", "smoking_status", "income_level"]

N_SAMPLE = 15000
K_RANGE = range(2,11)
K_FINAL = 4
BIRCH_THRESHOLD = 2.0

# ----------------------------------------------------------------------------
# DATOS
# ----------------------------------------------------------------------------

def load_data(drop_duplicates = True):
    df = pd.read_csv(DATA_PATH)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df

def get_features(df):
    "Return only the features that enter in the cluster"
    drop = LEAK_ALWAYS + ([] if USE_MARKERS else MARKERS)
    return df.drop(columns=[c for c in drop if c in df.columns])


def build_preprocessor(X):
    num_cols = [c for c in X.columns if c not in CAT_COLS + BIN_COLS]
    pre = ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("bin", "passthrough", BIN_COLS),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), CAT_COLS),
        ],
        sparse_threshold=0,
    )
    return pre, num_cols

# ----------------------------------------------------------------------------
# METRICAS
# ----------------------------------------------------------------------------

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
    res["NMI"] = normalized_mutual_info_score(y, labels)
    return res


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


def dbscan_grid(X, y, eps_list= (2.0,3.0,4.0,5.0), min_samples_list = (10, 30)):
    "Try DBSCAN for different eps and min_samples and return the metrics"
    rows = []
    for eps in eps_list:
        for min_samples in min_samples_list:
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
            row = {"Model": "DBSCAN", "eps": eps, "min_samples": min_samples, **evaluate(X,labels,y)}
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# FIGURAS
# ----------------------------------------------------------------------------

def plot_sweep(sweep):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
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
    fig, ax = plt.subplots(figsize=(7,4))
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


# ----------------------------------------------------------------------------
# PERFILADO
# ----------------------------------------------------------------------------

def profile_clusters(df, labels):
    """Summary table by cluster. It is used the original values and also includes
    the variables that were not used in the clustering (leakage variables)"""
    d = df.copy()
    d["cluster"] = labels
    g = d.groupby("cluster")
    num_cols = [c for c in df.select_dtypes("number").columns
                if c not in BIN_COLS + [TARGET]]
    profile = pd.DataFrame({"n": g.size()})
    profile["pct_total"] = profile["n"] / len(d)*100
    profile["diabetes_%"] = g[TARGET].mean() * 100
    profile = profile.join(g[num_cols].mean())
    profile = profile.join(g[BIN_COLS].mean()*100, rsuffix="_%")
    return profile, num_cols


def print_categorical(df, labels):
    "Print the distribution of categorical variables by cluster"
    for c in CAT_PROFILE:
       if c in df.columns:
           tab = pd.crosstab(labels, df[c], normalize="index") * 100
           print(f"\n% of {c} distribution by cluster")
           print(tab.round(1))



# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.set_option("display.width",200)
    pd.set_option("display.max_columns", 50)

    #1.Data
    df = load_data(True)
    y = df[TARGET].astype(int).to_numpy()
    X_raw = get_features(df)
    pre, num_cols = build_preprocessor(X_raw)
    X = np.asarray(pre.fit_transform(X_raw))
    print(f"Rows: {len(df)} | entry variables: {X_raw.shape[1]} -> {X.shape[1]} after one-hot")
    print(f"Global diabetes prevalence: {y.mean() * 100:.2f} %")

     # 2. Muestra para los barridos
    rng = np.random.default_rng(RS)
    idx = rng.choice(len(df), size=min(N_SAMPLE, len(df)), replace=False)
    X_s, y_s = X[idx], y[idx]

    # 3. Barrido de algoritmos y k
    print("\nBarrido de k...")
    sweep = sweep_k(X_s, y_s)
    sweep.to_csv(f"{OUT_DIR}/sweep_k.csv", index=False)
    print(sweep.round(3).to_string(index=False))
    plot_sweep(sweep)

    print("\nDBSCAN...")
    plot_kdistance(X_s)
    db = dbscan_grid(X_s, y_s)
    print(db.round(3).to_string(index=False))

    # 4. Modelo final (cambia K_FINAL / el modelo segun el barrido)
    km = KMeans(n_clusters=K_FINAL, init="k-means++", n_init=10, random_state=RS).fit(X)
    labels = km.labels_
    print(f"\nFinal Model: K-means con k={K_FINAL}")
    print(pd.Series(evaluate(X_s, labels[idx], y_s)).round(3))

    # 5. Perfilado
    profile, num_all = profile_clusters(df, labels)
    profile.to_csv(f"{OUT_DIR}/profile_clusters.csv")
    print("\nCluster profile:")
    print(profile.round(2).T)
    print_categorical(df, labels)

    # 6. Figuras
    heat_cols = num_all + BIN_COLS
    plot_prevalence(profile, y.mean() * 100)
    plot_heatmap(df, labels, heat_cols)
    print(f"\nTables and figures saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
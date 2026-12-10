"""
Funciones de gráficos para defender el apartado de regresión en el paper.

Todas las funciones guardan un PNG en `out_dir` y devuelven la ruta (o un
DataFrame, en el caso de la importancia por permutación). No llaman a plt.show().

Mapa gráfico -> apartado del paper (ver checklist):
  - plot_target_distribution       -> Data Description (¿cómo es la variable objetivo?)
  - plot_target_correlations       -> Data Description / Feature selection
  - plot_correlation_heatmap       -> Data Description (multicolinealidad)
  - plot_hyperparameter_search     -> Methodology (se probaron muchas configuraciones)
  - plot_model_comparison          -> Results (comparación entre modelos)
  - plot_generalization            -> Results (CV vs validación vs test: sobreajuste)
  - plot_time_vs_error             -> Results / Conclusions (coste vs rendimiento)
  - plot_pred_vs_actual            -> Results (calidad de las predicciones)
  - plot_residuals                 -> Results (supuestos, anomalías)
  - plot_error_by_target_range     -> Results (¿dónde falla el modelo?)
  - plot_permutation_importance    -> Results / Conclusions (qué variables importan)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.inspection import permutation_importance

DPI = 150
RS = 42
sns.set_theme(style="whitegrid", context="notebook")


# ----------------------------------------------------------------------------
# UTILIDADES
# ----------------------------------------------------------------------------

def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  figura guardada: {path}")
    return path


def _usar_log(valores, ratio=20):
    """True si la escala log ayuda (hay modelos con errores mucho mayores)."""
    v = np.asarray(valores, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    return len(v) > 1 and v.max() / v.min() > ratio


def _predecir(modelo, X):
    return np.asarray(modelo.predict(X), dtype=float)


# ----------------------------------------------------------------------------
# 1. EXPLORACIÓN DE DATOS (antes de modelar)
# ----------------------------------------------------------------------------

def plot_target_distribution(y, out_dir, target_name="diabetes_risk_score"):
    """Histograma + boxplot de la variable objetivo. Justifica métricas (MAE vs
    RMSE, MSLE...) y la estratificación por bins del split."""
    y = pd.Series(y).astype(float)
    q1, q3 = y.quantile([0.25, 0.75])
    iqr = q3 - q1
    pct_out = ((y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)).mean() * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [3, 1]})
    sns.histplot(y, kde=True, bins=50, ax=axes[0], color="tab:blue")
    axes[0].axvline(y.mean(), color="red", ls="--", label=f"media = {y.mean():.2f}")
    axes[0].axvline(y.median(), color="green", ls=":", label=f"mediana = {y.median():.2f}")
    axes[0].set(title=f"Distribución de {target_name} (asimetría = {y.skew():.2f})",
                xlabel=target_name, ylabel="Frecuencia")
    axes[0].legend()
    sns.boxplot(y=y, ax=axes[1], color="tab:blue")
    axes[1].set(title=f"Outliers (IQR): {pct_out:.2f}%", ylabel="")
    return _save(fig, out_dir, "01_target_distribution.png")


def plot_target_correlations(X, y, out_dir, top_n=20):
    """Correlación de Pearson de cada variable con el target (top_n por |r|)."""
    corr = X.corrwith(pd.Series(y, index=X.index)).dropna()
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index).head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(corr) + 2))
    ax.barh(corr.index, corr.values, color=np.where(corr.values >= 0, "tab:red", "tab:blue"))
    ax.axvline(0, color="k", lw=0.8)
    ax.set(title=f"Top {len(corr)} correlaciones con el target (rojo +, azul -)",
           xlabel="Correlación de Pearson")
    return _save(fig, out_dir, "02_target_correlations.png")


def plot_correlation_heatmap(X, y, out_dir, top_n=15, target_name="target"):
    """Heatmap entre las top_n variables más correlacionadas con el target.
    Sirve para discutir multicolinealidad (Ridge/Lasso/ElasticNet)."""
    d = X.copy()
    d[target_name] = np.asarray(y, dtype=float)
    top = d.corr()[target_name].drop(target_name).abs().nlargest(top_n).index.tolist()
    corr = d[top + [target_name]].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(0.7 * len(corr) + 4, 0.6 * len(corr) + 3))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", annot_kws={"size": 7},
                cmap="coolwarm", vmin=-1, vmax=1, linewidths=0.5, ax=ax)
    ax.set_title(f"Correlación entre las {top_n} variables más relacionadas con el target")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return _save(fig, out_dir, "03_correlation_heatmap.png")


# ----------------------------------------------------------------------------
# 2. BÚSQUEDA DE HIPERPARÁMETROS
# ----------------------------------------------------------------------------

def plot_hyperparameter_search(cv_results, out_dir):
    """Distribución del RMSE en CV de TODAS las configuraciones probadas por modelo.
    Demuestra que se exploraron varias configuraciones y cuánto importa el ajuste."""
    filas = []
    for nombre, df in cv_results.items():
        d = df["CV_RMSE"].dropna()
        filas += [{"Modelo": f"{nombre} (n={len(d)})", "CV_RMSE": v, "base": nombre} for v in d]
    if not filas:
        print("  [aviso] cv_results vacío, no se dibuja la búsqueda de hiperparámetros")
        return None
    d = pd.DataFrame(filas)
    orden = d.groupby("Modelo")["CV_RMSE"].median().sort_values().index.tolist()

    fig, ax = plt.subplots(figsize=(9, 0.5 * len(orden) + 2))
    sns.boxplot(data=d, y="Modelo", x="CV_RMSE", order=orden, ax=ax,
                color="lightsteelblue", showfliers=False)
    sns.stripplot(data=d, y="Modelo", x="CV_RMSE", order=orden, ax=ax,
                  color="k", size=3, alpha=0.5)
    if _usar_log(d["CV_RMSE"]):
        ax.set_xscale("log")
    ax.set(title="RMSE en CV de todas las configuraciones probadas (cada punto = 1 configuración)",
           xlabel="RMSE (CV, train)", ylabel="")
    return _save(fig, out_dir, "04_hyperparameter_search.png")


# ----------------------------------------------------------------------------
# 3. COMPARACIÓN DE MODELOS
# ----------------------------------------------------------------------------

def plot_model_comparison(val, test, out_dir, metrics=("RMSE", "MAE", "R2")):
    """Barras agrupadas validación vs test para cada métrica, modelos ordenados
    por RMSE en validación."""
    orden = val.sort_values("RMSE")["Modelo"].tolist()
    d = pd.concat([val.assign(Conjunto="Validación"), test.assign(Conjunto="Test")])
    fig, axes = plt.subplots(1, len(metrics), sharey=True,
                             figsize=(5.5 * len(metrics), 0.45 * len(orden) + 2.5))
    for i, (ax, m) in enumerate(zip(axes, metrics)):
        dm = d[["Modelo", "Conjunto", m]].copy()
        titulo = m
        if m == "R2":
            dm[m] = dm[m].clip(lower=-1)
            titulo = "R² (recortado en -1)"
        sns.barplot(data=dm, y="Modelo", x=m, hue="Conjunto", order=orden, ax=ax)
        if m != "R2" and _usar_log(dm[m]):
            ax.set_xscale("log")
            titulo += " (escala log)"
        ax.set(title=titulo, ylabel="")
        if i > 0 and ax.get_legend() is not None:
            ax.get_legend().remove()
    fig.suptitle("Comparación de modelos (ordenados por RMSE en validación)", y=1.02)
    return _save(fig, out_dir, "05_model_comparison.png")


def plot_generalization(resumen, val, test, out_dir):
    """RMSE en CV (train) vs validación vs test. Si el de CV es mucho menor que
    el de validación/test hay sobreajuste; si los tres son parecidos, generaliza."""
    d = resumen[["Modelo", "CV_RMSE"]].merge(
        val[["Modelo", "RMSE"]].rename(columns={"RMSE": "Validación"}), on="Modelo"
    ).merge(
        test[["Modelo", "RMSE"]].rename(columns={"RMSE": "Test"}), on="Modelo"
    ).rename(columns={"CV_RMSE": "CV (train)"})
    orden = d.sort_values("Validación")["Modelo"].tolist()
    largo = d.melt(id_vars="Modelo", var_name="Conjunto", value_name="RMSE")

    fig, ax = plt.subplots(figsize=(9, 0.5 * len(orden) + 2.5))
    sns.barplot(data=largo, y="Modelo", x="RMSE", hue="Conjunto", order=orden, ax=ax)
    if _usar_log(largo["RMSE"]):
        ax.set_xscale("log")
    ax.set(title="Generalización: RMSE en CV, validación y test", ylabel="")
    return _save(fig, out_dir, "06_generalization.png")


def plot_time_vs_error(resumen, val, out_dir):
    """Coste computacional (búsqueda + entrenamiento final) frente al error."""
    d = resumen.merge(val[["Modelo", "RMSE"]], on="Modelo")
    d["Tiempo_total_s"] = d["T_busqueda_s"] + d["T_final_s"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(d["Tiempo_total_s"], d["RMSE"], s=60, color="tab:blue")
    for _, r in d.iterrows():
        ax.annotate(r["Modelo"], (r["Tiempo_total_s"], r["RMSE"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xscale("log")
    if _usar_log(d["RMSE"]):
        ax.set_yscale("log")
    ax.set(title="Coste computacional vs error (abajo-izquierda es mejor)",
           xlabel="Tiempo total búsqueda + entrenamiento (s, log)", ylabel="RMSE validación")
    return _save(fig, out_dir, "07_time_vs_error.png")


# ----------------------------------------------------------------------------
# 4. DIAGNÓSTICO DE LOS MEJORES MODELOS
# ----------------------------------------------------------------------------

def plot_pred_vs_actual(modelos, nombres, X, y, out_dir, etiqueta="test", max_puntos=5000):
    """Predicho vs real para los modelos indicados. La diagonal es la predicción perfecta."""
    y = pd.Series(y)
    n = len(nombres)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.8), squeeze=False)
    idx = (np.random.default_rng(RS).choice(len(y), size=min(max_puntos, len(y)), replace=False))
    lo, hi = y.min(), y.max()
    for ax, nombre in zip(axes[0], nombres):
        pred = _predecir(modelos[nombre], X)
        ax.scatter(y.to_numpy()[idx], pred[idx], s=6, alpha=0.25)
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ss_res = np.nansum((y.to_numpy() - pred) ** 2)
        ss_tot = np.sum((y.to_numpy() - y.mean()) ** 2)
        ax.set(title=f"{nombre} (R² = {1 - ss_res / ss_tot:.4f})",
               xlabel="Valor real", ylabel="Valor predicho")
    fig.suptitle(f"Predicho vs real ({etiqueta})", y=1.02)
    return _save(fig, out_dir, f"08_pred_vs_actual_{etiqueta}.png")


def plot_residuals(modelo, nombre, X, y, out_dir, etiqueta="test", max_puntos=5000):
    """Cuatro paneles de diagnóstico de residuos: vs predicho, vs real, histograma y Q-Q."""
    y = np.asarray(y, dtype=float)
    pred = _predecir(modelo, X)
    res = y - pred
    idx = np.random.default_rng(RS).choice(len(y), size=min(max_puntos, len(y)), replace=False)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].scatter(pred[idx], res[idx], s=6, alpha=0.25)
    axes[0, 0].axhline(0, color="r", ls="--")
    axes[0, 0].set(title="Residuos vs predicho (¿heterocedasticidad?)",
                   xlabel="Predicho", ylabel="Residuo")
    axes[0, 1].scatter(y[idx], res[idx], s=6, alpha=0.25)
    axes[0, 1].axhline(0, color="r", ls="--")
    axes[0, 1].set(title="Residuos vs real (¿sesgo en los extremos?)",
                   xlabel="Real", ylabel="Residuo")
    sns.histplot(res, kde=True, bins=50, ax=axes[1, 0])
    axes[1, 0].set(title=f"Histograma de residuos (media = {np.nanmean(res):.3f}, "
                         f"std = {np.nanstd(res):.3f})", xlabel="Residuo")
    stats.probplot(res[np.isfinite(res)], dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title("Q-Q plot de residuos (normalidad)")
    fig.suptitle(f"Diagnóstico de residuos: {nombre} ({etiqueta})", y=1.01)
    return _save(fig, out_dir, f"09_residuals_{nombre.replace(' ', '_')}_{etiqueta}.png")


def plot_error_by_target_range(modelos, nombres, X, y, out_dir, n_bins=10, etiqueta="test"):
    """MAE por decil del target real: muestra en qué rango del riesgo falla cada modelo."""
    y = pd.Series(y).astype(float)
    bins = pd.qcut(y, q=n_bins, duplicates="drop")
    filas = []
    for nombre in nombres:
        err = np.abs(y.to_numpy() - _predecir(modelos[nombre], X))
        g = pd.Series(err, index=y.index).groupby(bins, observed=True).mean()
        for i, v in enumerate(g.values):
            filas.append({"Modelo": nombre, "Decil": i + 1, "MAE": v})
    d = pd.DataFrame(filas)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.lineplot(data=d, x="Decil", y="MAE", hue="Modelo", marker="o", ax=ax)
    ax.set(title=f"MAE por decil del target real ({etiqueta})",
           xlabel="Decil del target (1 = riesgo más bajo)")
    ax.set_xticks(range(1, int(d["Decil"].max()) + 1))
    return _save(fig, out_dir, f"10_error_by_target_range_{etiqueta}.png")


def plot_permutation_importance(modelo, nombre, X, y, out_dir, top_n=15,
                                n_samples=2000, n_repeats=5):
    """Importancia por permutación sobre las variables ORIGINALES: aumento del RMSE
    al barajar cada columna. Sirve para cualquier modelo (también SVR, KNN, GPR)."""
    y = pd.Series(y)
    if len(X) > n_samples:
        idx = X.sample(n=n_samples, random_state=RS).index
        Xs, ys = X.loc[idx], y.loc[idx]
    else:
        Xs, ys = X, y
    r = permutation_importance(modelo, Xs, ys, scoring="neg_root_mean_squared_error",
                               n_repeats=n_repeats, random_state=RS, n_jobs=1)
    imp = pd.DataFrame({"variable": X.columns, "aumento_RMSE": r.importances_mean,
                        "std": r.importances_std}).sort_values("aumento_RMSE", ascending=False)
    top = imp.head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(top) + 2))
    ax.barh(top["variable"], top["aumento_RMSE"], xerr=top["std"], color="tab:blue")
    ax.set(title=f"Importancia por permutación: {nombre}",
           xlabel="Aumento del RMSE al barajar la variable")
    _save(fig, out_dir, f"11_permutation_importance_{nombre.replace(' ', '_')}.png")
    return imp
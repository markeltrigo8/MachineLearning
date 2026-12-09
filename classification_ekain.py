from pathlib import Path
import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import f_oneway, tukey_hsd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import df_prep

os.chdir(Path(__file__).resolve().parent)
RS = 42

OUT_RES = Path("resultados_clasificacion")
OUT_RES.mkdir(exist_ok=True)

OUT_IMAGES = Path("images")
OUT_IMAGES.mkdir(exist_ok=True)


# Transformador integrado aquí para no modificar df_prep.py
class FeatureEngineerBRFSS(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        df["Cardio_Risk_Score"] = (
            df["HighBP"] + df["HighChol"] + df["HeartDiseaseorAttack"] + df["Stroke"]
        )
        df["BMI_x_Age"] = df["BMI"] * df["Age"]
        df["BMI_x_GenHlth"] = df["BMI"] * df["GenHlth"]
        df["Age_x_GenHlth"] = df["Age"] * df["GenHlth"]
        df["Is_Obese"] = (df["BMI"] >= 30).astype(int)
        df["Total_Unhealthy_Days"] = (df["PhysHlth"] + df["MentHlth"]).clip(upper=30)
        df["Healthy_Habits"] = df["PhysActivity"] + df["Fruits"] + df["Veggies"]
        return df


# Carga usando df_prep.py intacto. True = sin duplicados, igual que tabla_classification.py
X, y = df_prep.get_XyClasification(df_prep.load_data(True))
X_tr, X_val, X_te, y_tr, y_val, y_te = df_prep.split(X, y)
X_dev = pd.concat([X_tr, X_val])
y_dev = pd.concat([y_tr, y_val])

# Escalado selectivo usando df_prep.NUM_COLS + las nuevas variables numéricas
cols_escalar = df_prep.NUM_COLS + [
    "Cardio_Risk_Score",
    "BMI_x_Age",
    "BMI_x_GenHlth",
    "Age_x_GenHlth",
    "Total_Unhealthy_Days",
    "Healthy_Habits",
]
preprocesador_svm = ColumnTransformer(
    [("scaler", StandardScaler(), cols_escalar)],
    remainder="passthrough",
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
fe = FeatureEngineerBRFSS()

modelos = {
    "Tree": (
        make_pipeline(fe, DecisionTreeClassifier(random_state=RS)),
        {
            "decisiontreeclassifier__max_depth": [6, 8, 10, 12],
            "decisiontreeclassifier__min_samples_leaf": [30, 50, 100],
            "decisiontreeclassifier__criterion": ["gini", "entropy"],
            "decisiontreeclassifier__class_weight": [None, "balanced"],
        },
    ),
    "RF": (
        make_pipeline(
            fe,
            RandomForestClassifier(max_samples=0.5, n_jobs=1, random_state=RS),
        ),
        {
            "randomforestclassifier__n_estimators": [150, 250],
            "randomforestclassifier__max_depth": [12, 16, 20],
            "randomforestclassifier__min_samples_leaf": [15, 25, 50],
            "randomforestclassifier__max_features": ["sqrt", 0.3],
            "randomforestclassifier__class_weight": [None, "balanced", "balanced_subsample"],
        },
    ),
    "HGB": (
        make_pipeline(fe, HistGradientBoostingClassifier(random_state=RS)),
        {
            "histgradientboostingclassifier__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "histgradientboostingclassifier__max_iter": [300, 500, 700],
            "histgradientboostingclassifier__max_leaf_nodes": [15, 31, 63],
            "histgradientboostingclassifier__min_samples_leaf": [50, 100, 200],
            "histgradientboostingclassifier__l2_regularization": [1, 10, 25],
            "histgradientboostingclassifier__class_weight": [None, "balanced"],
        },
    ),
    "SVM_RBF": (
        make_pipeline(fe, preprocesador_svm, SVC(random_state=RS)),
        {
            "svc__C": [1, 10, 25],
            "svc__gamma": ["scale", 0.01, 0.001],
            "svc__class_weight": [None, "balanced"],
        },
    ),
}


def obtener_scores(modelo, X):
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    return modelo.decision_function(X)


def encontrar_mejor_umbral(modelo, X, y, cv):
    metodo = (
        "predict_proba"
        if hasattr(modelo, "predict_proba")
        else "decision_function"
    )
    scores_oof = cross_val_predict(
        modelo, X, y, cv=cv, method=metodo, n_jobs=2
    )
    if metodo == "predict_proba":
        scores_oof = scores_oof[:, 1]

    prec, rec, umbrales = precision_recall_curve(y, scores_oof)
    # Umbral que maximiza F2 (el recall pesa mas que la precision)
    f2_scores = 5 * (prec * rec) / (4 * prec + rec + 1e-12)
    return float(umbrales[np.argmax(f2_scores[:-1])])


def evaluar_con_umbral(modelo, X, y, umbral):
    score = obtener_scores(modelo, X)
    pred = (score >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(
        Umbral=umbral,
        Accuracy=accuracy_score(y, pred),
        Precision=precision_score(y, pred, zero_division=0),
        Recall=recall_score(y, pred, zero_division=0),
        Specificity=tn / (tn + fp),
        F1=f1_score(y, pred, zero_division=0),
        F2=fbeta_score(y, pred, beta=2),
        ROC_AUC=roc_auc_score(y, score),
        AP=average_precision_score(y, score),
        MCC=matthews_corrcoef(y, pred),
        FN=fn,
        FP=fp,
    )


filas = []
mejores_modelos = {}
params_guardados = {}
scores_cv = {}

for nombre, (est, params) in modelos.items():
    Xs, ys = X_dev, y_dev

    if nombre == "SVM_RBF" and len(X_dev) > 25000:
        Xs, _, ys, _ = train_test_split(
            X_dev, y_dev, train_size=25000, stratify=y_dev, random_state=RS
        )

    n_combinaciones = int(np.prod([len(v) for v in params.values()]))
    # n_jobs=3 evita el OSError [WinError 1450] de falta de RAM en Windows
    if n_combinaciones <= 25:
        bus = GridSearchCV(
            est, params, scoring="average_precision", cv=cv, n_jobs=3, refit=True
        )
    else:
        bus = RandomizedSearchCV(
            est,
            params,
            n_iter=30,
            scoring="average_precision",
            cv=cv,
            n_jobs=3,
            random_state=RS,
            refit=True,
        )

    bus.fit(Xs, ys)
    mejor_modelo = bus.best_estimator_
    mejores_modelos[nombre] = mejor_modelo
    params_guardados[nombre] = bus.best_params_

    mejor_umbral = encontrar_mejor_umbral(mejor_modelo, Xs, ys, cv)
    scores_cv[nombre] = cross_val_score(
        mejor_modelo, Xs, ys, cv=cv, scoring="average_precision", n_jobs=2
    )

    print(
        f"{nombre} | Mejores params: {bus.best_params_} | "
        f"AP CV: {bus.best_score_:.4f} | Umbral óptimo F2: {mejor_umbral:.4f}"
    )

    filas.append(
        {"Modelo": nombre, **evaluar_con_umbral(mejor_modelo, X_te, y_te, mejor_umbral)}
    )

# Ensemble suave combinando los dos mejores modelos (HGB + RF)
ensemble = VotingClassifier(
    estimators=[
        ("hgb", mejores_modelos["HGB"]),
        ("rf", mejores_modelos["RF"]),
    ],
    voting="soft",
    weights=[2, 1],
    n_jobs=2,
)
ensemble.fit(X_dev, y_dev)
mejores_modelos["Ensemble_HGB_RF"] = ensemble
umbral_ens = encontrar_mejor_umbral(ensemble, X_dev, y_dev, cv)
scores_cv["Ensemble_HGB_RF"] = cross_val_score(
    ensemble, X_dev, y_dev, cv=cv, scoring="average_precision", n_jobs=2
)
print(f"Ensemble (HGB+RF) | Umbral óptimo F2: {umbral_ens:.4f}")
filas.append(
    {"Modelo": "Ensemble_HGB_RF", **evaluar_con_umbral(ensemble, X_te, y_te, umbral_ens)}
)

# ------------------------------------------------------------------
# 1. GUARDADO DE RESULTADOS Y MODELOS ENTRENADOS
# ------------------------------------------------------------------
resultados_df = pd.DataFrame(filas).round(4)
print("\nResultados en Test:")
print(resultados_df.to_string(index=False))
resultados_df.to_csv(OUT_RES / "resultados_test.csv", index=False)

cv_df = pd.DataFrame(scores_cv)
cv_df.index.name = "fold"
cv_df.to_csv(OUT_RES / "cv_scores_ap.csv")

with open(OUT_RES / "mejores_hiperparametros.json", "w", encoding="utf-8") as f:
    json.dump(params_guardados, f, indent=2, default=str)

# Guarda los modelos entrenados para no tener que reentrenar en el futuro
joblib.dump(
    {"modelos": mejores_modelos, "umbrales": dict(zip(resultados_df["Modelo"], resultados_df["Umbral"]))},
    OUT_RES / "modelos_entrenados.joblib",
)

# ------------------------------------------------------------------
# 2. TEST ESTADÍSTICO ANOVA + TUKEY HSD (sobre AP en CV)
# ------------------------------------------------------------------
columnas = list(cv_df.columns)
grupos = [cv_df[c].values for c in columnas]
f_stat, p_val = f_oneway(*grupos)

anova_df = pd.DataFrame({"F": [round(float(f_stat), 4)], "p_valor": [float(p_val)]})
print(f"\nANOVA (AP en CV) -> F = {f_stat:.4f} | p-valor = {p_val:.4e}")
anova_df.to_csv(OUT_RES / "anova.csv", index=False)

if p_val < 0.05:
    res_tukey = tukey_hsd(*grupos)
    filas_tukey = []
    for i in range(len(columnas)):
        for j in range(i + 1, len(columnas)):
            pval_t = res_tukey.pvalue[i, j]
            filas_tukey.append({
                "Modelo_1": columnas[i],
                "Modelo_2": columnas[j],
                "Diferencia_media": round(float(res_tukey.statistic[i, j]), 4),
                "p_valor_ajustado": round(float(pval_t), 4),
                "Significativo_p005": bool(pval_t < 0.05),
            })
    tukey_df = pd.DataFrame(filas_tukey)
    print("\nTest post-hoc de Tukey HSD:")
    print(tukey_df.to_string(index=False))
    tukey_df.to_csv(OUT_RES / "tukey.csv", index=False)
else:
    print("ANOVA no significativo (p >= 0.05): no hay diferencias estadísticamente significativas.")

# ------------------------------------------------------------------
# 3. GENERACIÓN DE GRÁFICOS EN images/
# ------------------------------------------------------------------
umbrales_dict = dict(zip(resultados_df["Modelo"], resultados_df["Umbral"]))
modelos_4 = ["Tree", "RF", "HGB", "SVM_RBF"]

# Gráfico 1: Distribución de clases (con vs sin duplicados)
df_raw = df_prep.load_data(False)
df_dedup = df_prep.load_data(True)

dist_raw = df_raw[df_prep.TARGET_CLASIFICATION].value_counts(normalize=True).sort_index() * 100
dist_dedup = df_dedup[df_prep.TARGET_CLASIFICATION].value_counts(normalize=True).sort_index() * 100

fig, ax = plt.subplots(figsize=(7, 4.5))
x = np.arange(2)
ancho = 0.35
b1 = ax.bar(x - ancho / 2, dist_raw.values, ancho, label=f"Dataset original (n={len(df_raw):,})", color="#4C72B0")
b2 = ax.bar(x + ancho / 2, dist_dedup.values, ancho, label=f"Sin duplicados (n={len(df_dedup):,})", color="#DD8452")

ax.set_xticks(x)
ax.set_xticklabels(["No diabético (0)", "Diabético (1)"])
ax.set_ylabel("Porcentaje de muestras (%)")
ax.set_ylim(0, 100)
ax.set_title("Distribución de la variable objetivo y efecto de duplicados")
ax.legend()

for barras in [b1, b2]:
    for barra in barras:
        h = barra.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(barra.get_x() + barra.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
        )

fig.tight_layout()
fig.savefig(OUT_IMAGES / "1_distribucion_clases.png", dpi=200)
plt.close(fig)

# Gráfico 2: Curvas Precision-Recall (4 modelos base + baseline azar)
prevalencia = y_te.mean()
fig, ax = plt.subplots(figsize=(7.5, 5.5))
for nombre in modelos_4:
    mod = mejores_modelos[nombre]
    scores = obtener_scores(mod, X_te)
    ap = average_precision_score(y_te, scores)
    PrecisionRecallDisplay.from_predictions(
        y_te, scores, name=f"{nombre} (PR-AUC = {ap:.3f})", ax=ax
    )

ax.axhline(
    prevalencia,
    color="black",
    linestyle="--",
    linewidth=1.2,
    label=f"Clasificador aleatorio / Prevalencia ({prevalencia:.3f})",
)
ax.set_title("Curvas Precision-Recall en Test")
ax.set_xlabel("Recall (Sensibilidad)")
ax.set_ylabel("Precision")
ax.legend(loc="upper right")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT_IMAGES / "2_curvas_pr_4modelos.png", dpi=200)
plt.close(fig)

# Gráfico 3: Matrices de confusión normalizadas por filas (2x2)
fig, axs = plt.subplots(2, 2, figsize=(10, 8.5))
for ax, nombre in zip(axs.ravel(), modelos_4):
    mod = mejores_modelos[nombre]
    u = umbrales_dict[nombre]
    preds = (obtener_scores(mod, X_te) >= u).astype(int)
    ConfusionMatrixDisplay.from_predictions(
        y_te,
        preds,
        normalize="true",
        values_format=".1%",
        display_labels=["Sano (0)", "Diabético (1)"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title(f"{nombre} (Umbral F2 = {u:.3f})")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Clase Real")

fig.suptitle("Matrices de confusión normalizadas por fila (Test)", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_IMAGES / "3_matrices_confusion_2x2.png", dpi=200)
plt.close(fig)

# Gráfico 4: Precision, Recall y F2 frente al umbral (HGB)
mejor_nombre = "HGB"
mejor_mod = mejores_modelos[mejor_nombre]
umbral_elegido = umbrales_dict[mejor_nombre]

scores_hgb = obtener_scores(mejor_mod, X_te)
prec, rec, umbrales = precision_recall_curve(y_te, scores_hgb)
f2 = 5 * (prec[:-1] * rec[:-1]) / (4 * prec[:-1] + rec[:-1] + 1e-12)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(umbrales, prec[:-1], label="Precision", color="#4C72B0", linewidth=2)
ax.plot(umbrales, rec[:-1], label="Recall (Sensibilidad)", color="#55A868", linewidth=2)
ax.plot(umbrales, f2, label="F2-score (métrica objetivo)", color="#C44E52", linewidth=2.5)
ax.axvline(
    umbral_elegido,
    color="#C44E52",
    linestyle="--",
    linewidth=1.5,
    label=f"Umbral óptimo F2 ({umbral_elegido:.3f})",
)
ax.axvline(0.50, color="gray", linestyle=":", linewidth=1.5, label="Umbral por defecto (0.500)")

ax.set_title(f"Impacto del umbral de decisión en {mejor_nombre} (Test)")
ax.set_xlabel("Umbral de probabilidad")
ax.set_ylabel("Valor de la métrica")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend(loc="center right")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT_IMAGES / "4_umbral_f2_hgb.png", dpi=200)
plt.close(fig)

# Gráfico 5: Top 12 variables más importantes (HGB)
perm = permutation_importance(
    mejor_mod, X_te, y_te, scoring="average_precision", n_repeats=5, random_state=RS, n_jobs=2
)
imp_df = pd.Series(perm.importances_mean, index=X_te.columns).sort_values(ascending=True).tail(12)

fig, ax = plt.subplots(figsize=(7.5, 5))
imp_df.plot.barh(ax=ax, color="#4C72B0")
ax.set_title(f"Top 12 variables más influyentes en {mejor_nombre} (Permutation Importance)")
ax.set_xlabel("Caída media en PR-AUC al permutar la variable")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT_IMAGES / "5_importancia_variables_hgb.png", dpi=200)
plt.close(fig)

print(f"\nResultados guardados en: {OUT_RES.resolve()}")
print(f"Gráficos guardados en: {OUT_IMAGES.resolve()}")
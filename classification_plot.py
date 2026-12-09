from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    precision_recall_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import df_prep

os.chdir(Path(__file__).resolve().parent)
RS = 42

# Carpeta Project/images
OUT_IMAGES = Path("images")
OUT_IMAGES.mkdir(exist_ok=True)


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


# 1. Carga y partición exacta
X, y = df_prep.get_XyClasification(df_prep.load_data(True))
X_tr, X_val, X_te, y_tr, y_val, y_te = df_prep.split(X, y)
X_dev = pd.concat([X_tr, X_val])
y_dev = pd.concat([y_tr, y_val])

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

fe = FeatureEngineerBRFSS()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)

# 2. Modelos DIRECTOS con tus mejores hiperparámetros ya encontrados (sin búsqueda lenta)
modelos_fijos = {
    "Tree": make_pipeline(
        fe,
        DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=100,
            criterion="gini",
            class_weight="balanced",
            random_state=RS,
        ),
    ),
    "RF": make_pipeline(
        fe,
        RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=15,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=RS,
        ),
    ),
    "HGB": make_pipeline(
        fe,
        HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=100,
            l2_regularization=25,
            class_weight=None,
            random_state=RS,
        ),
    ),
    "SVM_RBF": make_pipeline(
        fe,
        preprocesador_svm,
        SVC(C=1, gamma=0.001, class_weight="balanced", random_state=RS),
    ),
}


def obtener_scores(modelo, X):
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    return modelo.decision_function(X)


def encontrar_umbral_f2(modelo, X, y, cv):
    metodo = "predict_proba" if hasattr(modelo, "predict_proba") else "decision_function"
    scores_oof = cross_val_predict(modelo, X, y, cv=cv, method=metodo, n_jobs=2)
    if metodo == "predict_proba":
        scores_oof = scores_oof[:, 1]
    prec, rec, umbrales = precision_recall_curve(y, scores_oof)
    f2_scores = 5 * (prec * rec) / (4 * prec + rec + 1e-12)
    return float(umbrales[np.argmax(f2_scores[:-1])])


mejores_modelos = {}
umbrales_f2 = {}

print("Entrenando únicamente los 4 modelos finales (tardará ~1 minuto)...")
for nombre, modelo in modelos_fijos.items():
    Xs, ys = X_dev, y_dev
    if nombre == "SVM_RBF" and len(X_dev) > 25000:
        Xs, _, ys, _ = train_test_split(
            X_dev, y_dev, train_size=25000, stratify=y_dev, random_state=RS
        )
    modelo.fit(Xs, ys)
    mejores_modelos[nombre] = modelo
    umbrales_f2[nombre] = encontrar_umbral_f2(modelo, Xs, ys, cv)
    print(f"Listo {nombre} | Umbral F2: {umbrales_f2[nombre]:.4f}")

# ------------------------------------------------------------------
# GRÁFICO 1 ★: Distribución de clases (con vs sin duplicados)
# ------------------------------------------------------------------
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

# ------------------------------------------------------------------
# GRÁFICO 2 ★: Curvas Precision-Recall (4 modelos + baseline azar)
# ------------------------------------------------------------------
modelos_4 = ["Tree", "RF", "HGB", "SVM_RBF"]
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

# ------------------------------------------------------------------
# GRÁFICO 3 ★: Matrices de confusión normalizadas por filas (2x2)
# ------------------------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(10, 8.5))
for ax, nombre in zip(axs.ravel(), modelos_4):
    mod = mejores_modelos[nombre]
    u = umbrales_f2[nombre]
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

# ------------------------------------------------------------------
# GRÁFICO 4 ★: Precision, Recall y F2 frente al umbral (HGB)
# ------------------------------------------------------------------
mejor_nombre = "HGB"
mejor_mod = mejores_modelos[mejor_nombre]
umbral_elegido = umbrales_f2[mejor_nombre]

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

# ------------------------------------------------------------------
# GRÁFICO 5: Top 12 variables más importantes (HGB)
# ------------------------------------------------------------------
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

print(f"\nTodos los gráficos guardados en: {OUT_IMAGES.resolve()}")
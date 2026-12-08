from pathlib import Path
import os
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import (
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
    train_test_split,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import df_prep

os.chdir(Path(__file__).resolve().parent)
RS = 42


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
        make_pipeline(fe, RandomForestClassifier(n_jobs=1, random_state=RS)),
        {
            "randomforestclassifier__n_estimators": [200, 400],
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

    mejor_umbral = encontrar_mejor_umbral(mejor_modelo, Xs, ys, cv)

    print(
        f"{nombre} | Mejores params: {bus.best_params_} | "
        f"AP CV: {bus.best_score_:.4f} | Umbral óptimo: {mejor_umbral:.4f}"
    )

    filas.append(
        {"Modelo": nombre, **evaluar_con_umbral(mejor_modelo, X_te, y_te, mejor_umbral)}
    )

# Ensemble suave combinando tus dos mejores modelos (HGB + RF)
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
umbral_ens = encontrar_mejor_umbral(ensemble, X_dev, y_dev, cv)
print(f"Ensemble (HGB+RF) | Umbral óptimo: {umbral_ens:.4f}")
filas.append(
    {"Modelo": "Ensemble_HGB_RF", **evaluar_con_umbral(ensemble, X_te, y_te, umbral_ens)}
)

resultados_df = pd.DataFrame(filas).round(4)
print("\nResultados en Test:")
print(resultados_df.to_string(index=False))
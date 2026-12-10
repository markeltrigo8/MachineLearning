import numpy as np
import df_prep
import pandas as pd
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, KBinsDiscretizer
from sklearn.naive_bayes import CategoricalNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import os
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from sklearn.svm import LinearSVC
from sklearn.metrics import (PrecisionRecallDisplay, recall_score, precision_score, f1_score, fbeta_score,
                             matthews_corrcoef, make_scorer,
                             average_precision_score, roc_auc_score,
                             precision_recall_curve)

RS = 42
OUTPUT_DIR = "./figures/classification"

def getXy():
    # Sacar todos los Xs e Ys
    X, y = df_prep.get_XyClasification(df_prep.load_data(True))
    X_train, X_val, X_test, y_train, y_val, y_test = df_prep.split(X, y)
    return X_train, X_val, X_test, y_train, y_val, y_test

def crearModelos():
    # Bayes
    discretizar = ColumnTransformer([
        ("bmi",  KBinsDiscretizer(encode="ordinal", strategy="quantile"), ["BMI"]),
        ("ment", KBinsDiscretizer(encode="ordinal", strategy="uniform"),  ["MentHlth"]),
        ("phys", KBinsDiscretizer(encode="ordinal", strategy="uniform"),  ["PhysHlth"]),
    ], remainder="passthrough")
    bayes = Pipeline([
        ("discretizar", discretizar),
        ("nb", CategoricalNB(min_categories=20))  
    ])
    bayes_params = {
        "discretizar__bmi__n_bins":    [3, 5, 7, 10],
        "discretizar__ment__n_bins":   [3, 5, 7, 10],
        "discretizar__phys__n_bins":   [3, 5, 7, 10],
        "nb__alpha":     loguniform(1e-2, 10),
        "nb__fit_prior": [True, False]  
    }

    # CART 
    cart = DecisionTreeClassifier(random_state=RS)
    cart_params = {
        "criterion":         ["gini", "entropy", "log_loss"],
        "splitter":          ["best", "random"],
        "max_depth":         [3, 4, 5, 6, 8, 10, 12, 15, 20, None],
        "min_samples_leaf":  [1, 5, 10, 25, 50, 100, 250],
        "min_samples_split": [2, 10, 25, 50, 100],
        "max_features":      [None, "sqrt", "log2", 0.5, 0.8],
        "ccp_alpha":         [0, 1e-5, 1e-4, 1e-3, 1e-2],
        "class_weight":      ["balanced", None, {0:1, 1:8}, {1:10}, {1:15}]
    }

    # Random Forest
    rand_for = RandomForestClassifier(random_state=RS)
    rf_params = {
        "n_estimators":      [100, 200, 300],
        "criterion":         ["gini", "entropy"],
        "max_depth":         [5, 8, 10, 15, 20, None],
        "min_samples_leaf":  [1, 5, 10, 25, 50],
        "min_samples_split": [2, 10, 25],
        "max_features":      ["sqrt", "log2", 0.3, 0.5],
        "max_samples":       [None, 0.5, 0.8],
        "class_weight":      ["balanced", "balanced_subsample", None]
    }

    # SVM lineal
    svm = make_pipeline(StandardScaler(), LinearSVC(max_iter=5000, random_state=RS))
    C = loguniform(1e-3, 1e2)
    cw = ["balanced", None, {0: 1, 1: 3}, {0: 1, 1: 5}]
    svm_params = [
    {"linearsvc__penalty": ["l2"], "linearsvc__loss": ["squared_hinge"], "linearsvc__dual": [False],
     "linearsvc__C": C, "linearsvc__class_weight": cw},
    {"linearsvc__penalty": ["l1"], "linearsvc__loss": ["squared_hinge"], "linearsvc__dual": [False],
     "linearsvc__C": C, "linearsvc__class_weight": cw}
]

    # Diccionario con el modelo, sus hiperparametros y el numero de combinaciones a probar
    modelos = {
        "Bayes":         [bayes,    bayes_params, 500],
        "CART":          [cart,     cart_params,  500],
        "Random Forest": [rand_for, rf_params,    200],   
        "SVM":           [svm,      svm_params,   500]
    }
    return modelos

def buscarModelos(modelos, X_train, y_train):
    mejores = {}

    for nombre, (modelo, params, n_iter) in modelos.items():
        print("Buscando:", nombre)
        busqueda = RandomizedSearchCV(modelo, params, n_iter=n_iter, scoring="roc_auc", cv=3,
                                      n_jobs=-1, random_state=RS)
        busqueda.fit(X_train, y_train)
        print(nombre, "->", busqueda.best_params_)
        mejores[nombre] = busqueda.best_estimator_

    return mejores

def obtener_scores(modelo, X):
    "Probabilidad de ser diabético; si el modelo no tiene predict_proba (LinearSVC) usa decision_function"
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1], 0.5
    return modelo.decision_function(X), 0.0   # umbral equivalente a predict() en SVM

def elegirUmbrales(mejores, X_val, y_val):
    "Para cada modelo, el umbral que maximiza F2 en validación"
    umbrales = {}

    for nombre, modelo in mejores.items():
        y_score, _ = obtener_scores(modelo, X_val)
        precision, recall, cortes = precision_recall_curve(y_val, y_score)
        precision, recall = precision[:-1], recall[:-1]   # el último punto no tiene umbral
        f2 = 5 * precision * recall / (4 * precision + recall + 1e-12) # numero final para no dividir entre 0
        umbrales[nombre] = float(cortes[np.argmax(f2)])

    return umbrales

def probarModelos(mejores, X_test, y_test, umbrales=None):
    filas = []

    for nombre, modelo in mejores.items():
        y_score, umbral_defecto = obtener_scores(modelo, X_test)
        u = umbral_defecto if umbrales is None else umbrales[nombre]
        y_pred = (y_score >= u).astype(int)

        filas.append({
            "Modelo":    nombre,
            "PR-AUC":    average_precision_score(y_test, y_score),
            "ROC-AUC":   roc_auc_score(y_test, y_score),
            "Recall":    recall_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "F1":        f1_score(y_test, y_pred),
            "F2":        fbeta_score(y_test, y_pred, beta=2),
            "MCC":       matthews_corrcoef(y_test, y_pred),
        })

    return pd.DataFrame(filas).round(4)

def crear_modelos_optimos(X_train, y_train):
    discretizar = ColumnTransformer(
        transformers=[
            ("bmi",  KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="quantile"), ["BMI"]),
            ("ment", KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="uniform"),  ["MentHlth"]),
            ("phys", KBinsDiscretizer(n_bins=3,  encode="ordinal", strategy="uniform"),  ["PhysHlth"]),
        ],
        remainder="passthrough",
    )
    bayes = Pipeline([
        ("discretizar", discretizar),
        ("nb", CategoricalNB(alpha=0.025093161149274474, fit_prior=True, min_categories=20)),
    ])

    cart = DecisionTreeClassifier(
        splitter="best", min_samples_split=50, min_samples_leaf=250,
        max_features=None, max_depth=12, criterion="gini",
        class_weight=None, ccp_alpha=0, random_state=RS,
    )

    rand_for = RandomForestClassifier(
        n_estimators=300, min_samples_split=25, min_samples_leaf=25,
        max_samples=None, max_features="log2", max_depth=15,
        criterion="gini", class_weight="balanced_subsample",
        n_jobs=-1, random_state=RS,
    )

    svm = make_pipeline(
        StandardScaler(),
        LinearSVC(
            C=0.5002808678323302, class_weight={0: 1, 1: 3}, dual=False,
            loss="squared_hinge", penalty="l1", max_iter=5000, random_state=RS,
        ),
    )

    modelos = {
        "Bayes": bayes.fit(X_train, y_train),
        "CART": cart.fit(X_train, y_train),
        "Random Forest": rand_for.fit(X_train, y_train),
        "SVM": svm.fit(X_train, y_train),
    }

    umbrales = {
        "Bayes": 0.05553843644512185,
        "CART": 0.10991957104557641,
        "Random Forest": 0.4038731419656211,
        "SVM": -0.3721472575623685,
    }

    return modelos, umbrales


def plot_resultados(X_test, y_test, modelos):
    #Plot 1 curva PR
    prevalencia = y_test.mean()
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for nombre, modelo in modelos.items():
        scores = obtener_scores(modelo, X_test)
        ap = average_precision_score(y_test, scores)
        PrecisionRecallDisplay.from_predictions(
            y_test, scores, name=f"{nombre} (PR-AUC = {ap:.3f})", ax=ax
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
    fig.savefig(OUTPUT_DIR / "2_curvas_pr_4modelos.png", dpi=200)
    plt.close(fig)

    #Plot 2 confusion matrixes
    
    

def main():
    X_train, X_val, X_test, y_train, y_val, y_test = getXy()
    #modelos = crearModelos()
    #mejores_modelos = buscarModelos(modelos, X_train, y_train)

    # Validacion: umbral con F2 y modelo con ROC-AUC
    #umbrales = elegirUmbrales(mejores_modelos, X_val, y_val)
    #resultadosVal = probarModelos(mejores_modelos, X_val, y_val, umbrales)
    #print("\n=== VALIDACIÓN ===")
    #print(resultadosVal)    
    #print("Umbrales:", umbrales)
    #ganador = resultadosVal.loc[resultadosVal["ROC-AUC"].idxmax(), "Modelo"]
    #print("Modelo elegido:", ganador)

    # Test final
    mejores_modelos, umbrales = crear_modelos_optimos(X_train, y_train)
    resultadosTest = probarModelos(mejores_modelos, X_test, y_test, umbrales)
    print("\n=== TEST ===")
    print(resultadosTest)

if __name__ == "__main__":
    main()
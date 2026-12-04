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
from sklearn.svm import LinearSVC
from sklearn.metrics import (recall_score, precision_score, f1_score, fbeta_score,
                             matthews_corrcoef, confusion_matrix, make_scorer)

RS = 42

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
        "class_weight":      ["balanced", None, {0: 1, 1: 3}, {0: 1, 1: 5}]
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
        "Bayes":         [bayes,    bayes_params, 200],
        "CART":          [cart,     cart_params,  200],
        "Random Forest": [rand_for, rf_params,    200],   
        "SVM":           [svm,      svm_params,   200]
    }
    return modelos

def buscarModelos(modelos, X_train, y_train):
    f2 = make_scorer(fbeta_score, beta=2)
    mejores = {}

    for nombre, (modelo, params, n_iter) in modelos.items():
        print("Buscando:", nombre)
        busqueda = RandomizedSearchCV(modelo, params, n_iter=n_iter, scoring=f2, cv=3,
                                      n_jobs=-1, random_state=RS)
        busqueda.fit(X_train, y_train)
        print(nombre, "->", busqueda.best_params_)
        mejores[nombre] = busqueda.best_estimator_

    return mejores

def probarModelos(mejores, X_val, y_val):
    # Listas de métricas
    sensitivity, specificity, precision = [], [], []
    f1, f2, mcc = [], [], []
    fn_l, fp_l = [], []

    # Pruebas sobre validación con los mejores hiperparametros encontrados
    for modelo in mejores.values():
        y_val_pred = modelo.predict(X_val)

        sensitivity.append(recall_score(y_val, y_val_pred, pos_label=1))
        specificity.append(recall_score(y_val, y_val_pred, pos_label=0))
        precision.append(precision_score(y_val, y_val_pred, zero_division=0))
        f1.append(f1_score(y_val, y_val_pred))
        f2.append(fbeta_score(y_val, y_val_pred, beta=2))
        mcc.append(matthews_corrcoef(y_val, y_val_pred))

        tn, fp, fn, tp = confusion_matrix(y_val, y_val_pred).ravel()
        fn_l.append(fn); fp_l.append(fp)

    # Data frame de resultados
    resultados = pd.DataFrame({
        "Modelo":      list(mejores.keys()),
        "Sensitivity": np.round(sensitivity, 4),
        "Specificity": np.round(specificity, 4),
        "Precision":   np.round(precision, 4),
        "F1":          np.round(f1, 4),
        "F2":          np.round(f2, 4),
        "MCC":         np.round(mcc, 4),
        "FN":          fn_l,
        "FP":          fp_l,
    })
    return resultados

def crear_modelos_optimos(X_train, y_train):
    discretizar = ColumnTransformer(
        transformers=[
            ("bmi",  KBinsDiscretizer(n_bins=7, encode="ordinal", strategy="quantile"), ["BMI"]),
            ("ment", KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="uniform"),  ["MentHlth"]),
            ("phys", KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="uniform"),  ["PhysHlth"]),
        ],
        remainder="passthrough",
    )
    bayes = Pipeline([
        ("discretizar", discretizar),
        ("nb", CategoricalNB(alpha=0.07108253772669106, fit_prior=False)),
    ])

    cart = DecisionTreeClassifier(
        splitter="best", min_samples_split=10, min_samples_leaf=100,
        max_features=0.8, max_depth=None, criterion="entropy",
        class_weight="balanced", ccp_alpha=0.0001, random_state=RS,
    )

    rand_for = RandomForestClassifier(
        n_estimators=300, min_samples_split=10, min_samples_leaf=50,
        max_samples=None, max_features=0.3, max_depth=None,
        criterion="gini", class_weight="balanced",
        n_jobs=-1, random_state=RS,
    )

    svm = make_pipeline(
        StandardScaler(),
        LinearSVC(
            C=0.004077930064886687, class_weight="balanced", dual=False,
            loss="squared_hinge", penalty="l1", random_state=RS,
        ),
    )

    return {
        "Bayes": bayes.fit(X_train, y_train),
        "CART": cart.fit(X_train, y_train),
        "Random Forest": rand_for.fit(X_train, y_train),
        "SVM": svm.fit(X_train, y_train),
    }

def main():
    X_train, X_val, X_test, y_train, y_val, y_test = getXy()
    #modelos = crearModelos()
    #mejores = buscarModelos(modelos, X_train, y_train)
    #resultados = probarModelos(mejores, X_val, y_val)
    #print(resultados)

    # Test final
    mejores_modelos = crear_modelos_optimos(X_train, y_train)
    resultadosTest = probarModelos(mejores_modelos, X_test, y_test)
    print(resultadosTest)

if __name__ == "__main__":
    main()
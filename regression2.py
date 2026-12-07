import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn import linear_model
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    DotProduct,
    Matern,
    RationalQuadratic,
    WhiteKernel,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_log_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR, LinearSVR, NuSVR
from sklearn.tree import DecisionTreeRegressor

from df_prep2 import get_XyRegression, load_data

RS = 42
SCORING = "neg_root_mean_squared_error"   # métrica que se optimiza en la búsqueda
CV = KFold(n_splits=3, shuffle=True, random_state=RS)

DROP_COLS_SIN_PRUEBAS = ['diagnosed_diabetes','diabetes_stage','glucose_fasting','glucose_postprandial',
                         'insulin_level','cholesterol_total','hdl_cholesterol','ldl_cholesterol','triglycerides', 'hba1c',]

# 2. Escenario clínico / con analítica de sangre (incluye lípidos, insulina y glucosa en ayunas)
DROP_COLS_CON_PRUEBAS = ['diagnosed_diabetes','diabetes_stage','diabetes_risk_score','glucose_postprandial',]
warnings.filterwarnings("ignore", message="The total space of parameters")


# ----------------------------------------------------------------------------
# DATOS
# ----------------------------------------------------------------------------

def split_regression(X, y, n_bins=10):
    """60% train, 20% val, 20% test. Se estratifica por bins de cuantiles del
    target continuo (el target sigue siendo float)."""
    bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
    X_temp, X_test, y_temp, y_test, bins_temp, _ = train_test_split(
        X, y, bins, test_size=0.2, random_state=RS, stratify=bins
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=RS, stratify=bins_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def subsample(X, y, n):
    """Submuestra aleatoria con semilla fija (n=None -> todo el conjunto)."""
    if n is None or n >= len(X):
        return X, y
    idx = X.sample(n=n, random_state=RS).index
    return X.loc[idx], y.loc[idx]


# ----------------------------------------------------------------------------
# MODELOS E HIPERPARÁMETROS
# Cada entrada: estimador, espacio de búsqueda, n_iter, filas para la búsqueda
# y filas para el entrenamiento final (None = todo el train)
# ----------------------------------------------------------------------------

def crear_busquedas():
    # --- Lineales ---
    linear = linear_model.LinearRegression()
    linear_params = {
        "fit_intercept": [True, False],
        "positive": [False, True],
    }

    ridge = make_pipeline(StandardScaler(), linear_model.Ridge())
    ridge_params = {
        "ridge__alpha": loguniform(1e-3, 1e3),
        "ridge__solver": ["auto", "svd", "cholesky", "lsqr"],
    }

    lasso = make_pipeline(
        StandardScaler(), linear_model.Lasso(max_iter=10000, random_state=RS)
    )
    lasso_params = {
        "lasso__alpha": loguniform(1e-5, 1e0),
        "lasso__selection": ["cyclic", "random"],
    }

    elastic = make_pipeline(
        StandardScaler(), linear_model.ElasticNet(max_iter=10000, random_state=RS)
    )
    elastic_params = {
        "elasticnet__alpha": loguniform(1e-5, 1e0),
        "elasticnet__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
    }

    sgd = make_pipeline(
        StandardScaler(), linear_model.SGDRegressor(max_iter=2000, random_state=RS)
    )
    sgd_params = {
        "sgdregressor__alpha": loguniform(1e-6, 1e-1),
        "sgdregressor__penalty": ["l2", "l1", "elasticnet"],
        "sgdregressor__learning_rate": ["invscaling", "adaptive", "constant"],
        "sgdregressor__eta0": loguniform(1e-4, 1e-2),
        "sgdregressor__loss": ["squared_error", "huber"],
    }

    # --- Robustos ---
    ransac = linear_model.RANSACRegressor(random_state=RS)
    ransac_params = {
        "residual_threshold": [None, 1.0, 2.0, 3.5, 5.0],
        "min_samples": [0.05, 0.1, 0.3, 0.5],
        "max_trials": [100, 300],
    }

    theilsen = linear_model.TheilSenRegressor(random_state=RS, n_jobs=1)
    theilsen_params = {
        "max_subpopulation": [1000, 5000, 10000],
    }

    huber = make_pipeline(StandardScaler(), linear_model.HuberRegressor(max_iter=2000))
    huber_params = {
        "huberregressor__epsilon": [1.1, 1.35, 1.5, 2.0, 2.5],
        "huberregressor__alpha": loguniform(1e-6, 1e-1),
    }

    quantile = make_pipeline(
        StandardScaler(), linear_model.QuantileRegressor(quantile=0.5, solver="highs")
    )
    quantile_params = {
        "quantileregressor__alpha": loguniform(1e-6, 1e-1),
    }

    # --- Árbol ---
    tree = DecisionTreeRegressor(random_state=RS)
    tree_params = {
        "criterion": ["squared_error", "friedman_mse"],
        "max_depth": [3, 5, 7, 10, 15, None],
        "min_samples_leaf": [1, 5, 10, 25, 50, 100],
        "min_samples_split": [2, 10, 25, 50],
        "max_features": [None, "sqrt", 0.5, 0.8],
        "ccp_alpha": [0, 1e-4, 1e-3, 1e-2],
    }

    # --- Polinómicos (grado 2 fijo: grado 3 explota el número de columnas) ---
    poly_base = make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        linear_model.LinearRegression(),
    )
    poly_base_params = {
        "polynomialfeatures__interaction_only": [False, True],
        "linearregression__fit_intercept": [True, False],
    }

    poly_ridge = make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(),
        linear_model.Ridge(),
    )
    poly_ridge_params = {
        "polynomialfeatures__interaction_only": [False, True],
        "ridge__alpha": loguniform(1e-2, 1e4),
    }

    poly_lasso = make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(),
        linear_model.LassoLars(max_iter=2000),
    )
    poly_lasso_params = {
        "polynomialfeatures__interaction_only": [False, True],
        "lassolars__alpha": loguniform(1e-5, 1e-1),
    }

    # --- SVM ---
    gamma_opts = ["scale", "auto", 0.001, 0.01, 0.1]

    svr = make_pipeline(StandardScaler(), SVR())
    svr_params = {
        "svr__kernel": ["rbf", "linear"],
        "svr__C": loguniform(1, 300),
        "svr__epsilon": [0.01, 0.1, 0.5, 1.0],
        "svr__gamma": gamma_opts,
    }

    nu_svr = make_pipeline(StandardScaler(), NuSVR())
    nu_svr_params = {
        "nusvr__kernel": ["rbf", "linear"],
        "nusvr__C": loguniform(1, 300),
        "nusvr__nu": [0.1, 0.2, 0.3, 0.5, 0.7],
        "nusvr__gamma": gamma_opts,
    }

    linear_svr = make_pipeline(
        StandardScaler(), LinearSVR(dual=True, max_iter=20000, random_state=RS)
    )
    linear_svr_params = {
        "linearsvr__C": loguniform(1e-3, 1e2),
        "linearsvr__epsilon": [0.0, 0.01, 0.1, 0.5, 1.0],
        "linearsvr__loss": ["epsilon_insensitive", "squared_epsilon_insensitive"],
    }

    # --- Proceso gaussiano ---
    gpr_base = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1.0),
            random_state=RS,
        ),
    )
    gpr = TransformedTargetRegressor(regressor=gpr_base, transformer=StandardScaler())
    gpr_params = {
        "regressor__gaussianprocessregressor__kernel": [
            ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1.0),
            ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(1.0),
            ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(1.0),
            ConstantKernel(1.0) * RationalQuadratic() + WhiteKernel(1.0),
            ConstantKernel(1.0) * DotProduct() + WhiteKernel(1.0),
        ],
        "regressor__gaussianprocessregressor__n_restarts_optimizer": [0, 1, 2],
    }

    # --- KNN ---
    knn = make_pipeline(StandardScaler(), KNeighborsRegressor())
    knn_params = {
        "kneighborsregressor__n_neighbors": [3, 5, 10, 20, 50, 100],
        "kneighborsregressor__weights": ["uniform", "distance"],
        "kneighborsregressor__p": [1, 2],
    }

    # nombre: (estimador, params, n_iter, filas_busqueda, filas_entrenamiento_final)
    return {
        "Linear":       (linear,     linear_params,     4,  None,  None),
        "Ridge":        (ridge,      ridge_params,      30, None,  None),
        "Lasso":        (lasso,      lasso_params,      30, None,  None),
        "ElasticNet":   (elastic,    elastic_params,    30, None,  None),
        "SGDRegressor": (sgd,        sgd_params,        40, None,  None),
        "RANSAC":       (ransac,     ransac_params,     20, None,  None),
        "TheilSen":     (theilsen,   theilsen_params,   3,  10000, None),
        "Huber":        (huber,      huber_params,      20, 20000, None),
        "Tree":         (tree,       tree_params,       60, None,  None),
        "Poly base":    (poly_base,  poly_base_params,  4,  None,  None),
        "Poly ridge":   (poly_ridge, poly_ridge_params, 15, None,  None),
        "Poly lasso":   (poly_lasso, poly_lasso_params, 10, 20000, None),
        "Quantile":     (quantile,   quantile_params,   8,  5000,  None),
        "SVR":          (svr,        svr_params,        15, 3000,  10000),
        "NuSVR":        (nu_svr,     nu_svr_params,     15, 3000,  10000),
        "LinearSVR":    (linear_svr, linear_svr_params, 20, None,  None),
        "GPR":          (gpr,        gpr_params,        8,  1500,  3000),
        "KNN":          (knn,        knn_params,        30, None,  None),
    }


def tam_espacio(params):
    """Nº de combinaciones si todo son listas; infinito si hay distribuciones."""
    n = 1
    for v in params.values():
        if not isinstance(v, list):
            return np.inf
        n *= len(v)
    return n


# ----------------------------------------------------------------------------
# BÚSQUEDA DE HIPERPARÁMETROS (solo sobre train, con validación cruzada)
# ----------------------------------------------------------------------------

def buscar_hiperparametros(busquedas, X_train, y_train):
    """Devuelve los mejores modelos ya entrenados sobre su subconjunto final
    y una tabla resumen de la búsqueda."""
    mejores = {}
    resumen = []

    for nombre, (est, params, n_iter, n_busq, n_final) in busquedas.items():
        print(f"\nBuscando: {nombre}")
        X_b, y_b = subsample(X_train, y_train, n_busq)

        t0 = time.time()
        busqueda = RandomizedSearchCV(
            est,
            params,
            n_iter=int(min(n_iter, tam_espacio(params))),
            scoring=SCORING,
            cv=CV,
            n_jobs=-1,
            random_state=RS,
            error_score=np.nan,
        )
        busqueda.fit(X_b, y_b)
        t_busqueda = time.time() - t0
        print(f"  Mejores parámetros: {busqueda.best_params_}")
        print(f"  CV RMSE: {-busqueda.best_score_:.4f} | "
              f"filas búsqueda: {len(X_b)} | tiempo: {t_busqueda:.1f}s")

        # Reentrenar la mejor configuración sobre el subconjunto final
        X_f, y_f = subsample(X_train, y_train, n_final)
        t0 = time.time()
        modelo = clone(busqueda.best_estimator_).fit(X_f, y_f)
        t_final = time.time() - t0
        print(f"  Entrenamiento final: {len(X_f)} filas, {t_final:.1f}s")

        mejores[nombre] = modelo
        resumen.append({
            "Modelo": nombre,
            "CV_RMSE": round(-busqueda.best_score_, 4),
            "Filas_busqueda": len(X_b),
            "Filas_final": len(X_f),
            "T_busqueda_s": round(t_busqueda, 1),
            "T_final_s": round(t_final, 1),
        })

    return mejores, pd.DataFrame(resumen)


# ----------------------------------------------------------------------------
# MÉTRICAS
# ----------------------------------------------------------------------------

def n_regresores(modelo, X):
    """Nº de regresores que el modelo usa realmente (np.nan si no está definido)."""
    if isinstance(modelo, TransformedTargetRegressor):
        modelo = modelo.regressor_

    if isinstance(modelo, Pipeline):
        pasos = [p for _, p in modelo.steps[:-1]]
        final = modelo.steps[-1][1]
    else:
        pasos, final = [], modelo

    if isinstance(final, (SVR, NuSVR, KNeighborsRegressor,
                          DecisionTreeRegressor, GaussianProcessRegressor)):
        return np.nan

    if isinstance(final, (linear_model.Lasso, linear_model.LassoLars,
                          linear_model.ElasticNet)):
        return int(np.count_nonzero(final.coef_))

    for paso in pasos:
        if isinstance(paso, PolynomialFeatures):
            return paso.n_output_features_

    return X.shape[1]


def adjusted_r2_score(y_true, y_pred, p):
    if np.isnan(p):
        return np.nan
    n = len(y_true)
    if n - p - 1 <= 0:
        return np.nan
    r2 = r2_score(y_true, y_pred)
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


def evaluar(modelos, X, y):
    filas = []
    for nombre, modelo in modelos.items():
        y_pred = modelo.predict(X)
        try:
            msle = mean_squared_log_error(y, y_pred)
        except ValueError:          # predicciones negativas
            msle = np.nan
        filas.append({
            "Modelo": nombre,
            "MAE": mean_absolute_error(y, y_pred),
            "MAPE": mean_absolute_percentage_error(y, y_pred),
            "RMSE": root_mean_squared_error(y, y_pred),
            "MSLE": msle,
            "R2": r2_score(y, y_pred),
            "R2_adj": adjusted_r2_score(y, y_pred, n_regresores(modelo, X)),
        })
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------

def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)

    df = load_data(True)
    print("Duplicados:", df.duplicated().sum())
    #PRIMERO CREAR MODELO SIN PRUBEAS MEDICAS
    X, y = get_XyRegression(df, drop_cols=DROP_COLS_SIN_PRUEBAS)
    print(f"Columnas eliminadas de X: {DROP_COLS_SIN_PRUEBAS} | X: {X.shape}")

    X_train, X_val, X_test, y_train, y_val, y_test = split_regression(X, y)
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # 1. Búsqueda de hiperparámetros (solo con train)
    print("\n ======== HYPERPARAMETER SEARCH (CV sobre train) ======== ")
    busquedas = crear_busquedas()
    mejores, resumen = buscar_hiperparametros(busquedas, X_train, y_train)
    print("\n ======== SEARCH SUMMARY ======== ")
    print(resumen.to_string(index=False))

    # 2. Validación: aquí se elige el ganador
    print("\n ======== HYPERPARAMETERS VALIDATION ======== ")
    val = evaluar(mejores, X_val, y_val)
    print(val)

    ganador = val.loc[val["RMSE"].idxmin(), "Modelo"]
    print(f"\nMejor modelo según RMSE en validación: {ganador}")

    # 3. Test (misma tabla que antes, para el paper)
    print("\n ======== FINAL TEST ======== ")
    test = evaluar(mejores, X_test, y_test)
    print(test)
    print(f"\nResultado en test del modelo seleccionado en validación ({ganador}):")
    print(test[test["Modelo"] == ganador].to_string(index=False))
    
    #print("================ MODELO CON PRUEBAS MEDICAS ================")
    #CREAR MODELO CON PRUEBAS MEDICAS
    #X, y = get_XyRegression(df, drop_cols=DROP_COLS_CON_PRUEBAS)
    #print(f"Columnas eliminadas de X: {DROP_COLS_CON_PRUEBAS} | X: {X.shape}")
    
    #X_train, X_val, X_test, y_train, y_val, y_test = split_regression(X, y)
    #print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    
    # 1. Búsqueda de hiperparámetros (solo con train)
    #print("\n ======== HYPERPARAMETER SEARCH (CV sobre train) ======== ")
    #busquedas = crear_busquedas()
    #mejores, resumen = buscar_hiperparametros(busquedas, X_train, y_train)
    #print("\n ======== SEARCH SUMMARY ======== ")
    #print(resumen.to_string(index=False))
    
    # 2. Validación: aquí se elige el ganador
    #print("\n ======== HYPERPARAMETERS VALIDATION ======== ")
    #val = evaluar(mejores, X_val, y_val)
    #print(val)
    
    #ganador = val.loc[val["RMSE"].idxmin(), "Modelo"]
    #print(f"\nMejor modelo según RMSE en validación: {ganador}")
    
    # 3. Test (misma tabla que antes, para el paper)
    #print("\n ======== FINAL TEST ======== ")
    #test = evaluar(mejores, X_test, y_test)
    #print(test)
    #print(f"\nResultado en test del modelo seleccionado en validación ({ganador}):")
    #print(test[test["Modelo"] == ganador].to_string(index=False))


if __name__ == "__main__":
    main()
import os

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
import regression_plots as rp

FIG_DIR = "./figures/regression"
RES_DIR = "./results/regression"

TARGET = "diabetes_risk_score"
TARGET_2 = "hba1c"

RS = 42
SCORING = "neg_root_mean_squared_error"  #Metrica utilizada para buscar el mejor modelo
CV = KFold(n_splits=3, shuffle=True, random_state=RS)

DROP_COLS_SIN_PRUEBAS = ['diagnosed_diabetes','diabetes_stage','glucose_fasting','glucose_postprandial',
                         'insulin_level','cholesterol_total','hdl_cholesterol','ldl_cholesterol','triglycerides', 'hba1c', 'diabetes_risk_score',]


#Dividir el dataset en 60% train 20% validation 20% test
def split_regression(X, y, n_bins=10):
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
    assert X.index.is_unique, "El índice de X debe ser único para usar .loc"
    idx = X.sample(n=n, random_state=RS).index
    return X.loc[idx], y.loc[idx]



#Crear los modelos y define cuales son los hiperparametros a modificar
def crear_busquedas():
    # --- Lineales ---
    linear = linear_model.LinearRegression()
    linear_params = {}                                   # ninguno

    ridge = make_pipeline(StandardScaler(), linear_model.Ridge())
    ridge_params = {
        "ridge__alpha": loguniform(1e-3, 1e3),
    }

    lasso = make_pipeline(
        StandardScaler(), linear_model.Lasso(max_iter=10000, random_state=RS)
    )
    lasso_params = {
        "lasso__alpha": loguniform(1e-5, 1e0),
    }

    elastic = make_pipeline(
        StandardScaler(), linear_model.ElasticNet(max_iter=10000, random_state=RS)
    )
    elastic_params = {
        "elasticnet__alpha": loguniform(1e-5, 1e0),
        "elasticnet__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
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
        "n_subsamples": [None, 50, 100, 200],  # debe ser >= nº de columnas + 1
    }

    huber = make_pipeline(StandardScaler(), linear_model.HuberRegressor(max_iter=2000))
    huber_params = {
        "huberregressor__epsilon": [1.1, 1.35, 1.5, 2.0, 2.5],
        "huberregressor__alpha": loguniform(1e-6, 1e-1),
    }

    # --- Árbol ---
    tree = DecisionTreeRegressor(random_state=RS)
    tree_params = {
        "max_depth": [3, 5, 7, 10, 15, None],
        "min_samples_leaf": [1, 5, 10, 25, 50, 100],
        "ccp_alpha": [0, 1e-4, 1e-3, 1e-2],
    }

    # --- Polinómicos: solo degree (+ alpha en Ridge) ---
    poly_base = make_pipeline(
        PolynomialFeatures(include_bias=False),
        linear_model.LinearRegression(),
    )
    poly_base_params = {
        "polynomialfeatures__degree": [1, 2, 3],
    }

    poly_ridge = make_pipeline(
        PolynomialFeatures(include_bias=False),
        StandardScaler(),
        linear_model.Ridge(),
    )
    poly_ridge_params = {
        "polynomialfeatures__degree": [1, 2, 3],
        "ridge__alpha": loguniform(1e-2, 1e4),
    }

    poly_lasso = make_pipeline(
        PolynomialFeatures(include_bias=False),
        StandardScaler(),
        linear_model.LassoLars(alpha=0.001, max_iter=2000),   # alpha fijo
    )
    poly_lasso_params = {
        "polynomialfeatures__degree": [1, 2, 3],
    }

    # --- Modelos que NO están en la tabla: hiperparámetros fijos (los de regression.py) ---
    sgd = make_pipeline(
        StandardScaler(), linear_model.SGDRegressor(max_iter=2000, random_state=RS)
    )
    quantile = make_pipeline(
        StandardScaler(), linear_model.QuantileRegressor(quantile=0.5, solver="highs")
    )
    svr = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=30, epsilon=0.01, gamma="scale"))
    nu_svr = make_pipeline(StandardScaler(), NuSVR(kernel="rbf", C=30, nu=0.2, gamma="scale"))
    linear_svr = make_pipeline(
        StandardScaler(), LinearSVR(C=30, epsilon=0.01, max_iter=20000, random_state=RS)
    )
    gpr_base = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1.0),
            n_restarts_optimizer=2,
            random_state=RS,
        ),
    )
    gpr = TransformedTargetRegressor(regressor=gpr_base, transformer=StandardScaler())
    knn = make_pipeline(
        StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance")
    )

    # nombre: (estimador, params, n_iter, filas_busqueda, filas_entrenamiento_final)
    return {
        "Linear":       (linear,     linear_params,     1,  None,  None),
        "Ridge":        (ridge,      ridge_params,      30, None,  None),
        "Lasso":        (lasso,      lasso_params,      30, None,  None),
        "ElasticNet":   (elastic,    elastic_params,    30, None,  None),
        "SGDRegressor": (sgd,        {},                1,  None,  None),
        "RANSAC":       (ransac,     ransac_params,     20, None,  None),
        "TheilSen":     (theilsen,   theilsen_params,   8,  10000, None),
        "Huber":        (huber,      huber_params,      20, 20000, None),
        "Tree":         (tree,       tree_params,       40, None,  None),
        "Poly base":    (poly_base,  poly_base_params,  3,  None,  None),
        "Poly ridge":   (poly_ridge, poly_ridge_params, 15, None,  None),
        "Poly lasso":   (poly_lasso, poly_lasso_params, 3,  20000, None),
        "Quantile":     (quantile,   {},                1,  5000,  None),
        "SVR":          (svr,        {},                1,  3000,  10000),
        "NuSVR":        (nu_svr,     {},                1,  3000,  10000),
        "LinearSVR":    (linear_svr, {},                1,  None,  None),
        "GPR":          (gpr,        {},                1,  1500,  3000),
        "KNN":          (knn,        {},                1,  None,  None),
    }


def tam_espacio(params):
    """Nº de combinaciones si todo son listas; infinito si hay distribuciones.
    params puede ser un dict o una lista de dicts."""
    if isinstance(params, (list, tuple)):
        return sum(tam_espacio(p) for p in params)

    n = 1
    for v in params.values():
        if not isinstance(v, list):
            return np.inf
        n *= len(v)
    return n


#Buscar hyperparametros sobre el train

def buscar_hiperparametros(busquedas, X_train, y_train):
    """Devuelve (mejores modelos entrenados, tabla resumen, resultados de CV por modelo)."""
    mejores = {}
    resumen = []
    cv_results = {}

    for nombre, (est, params, n_iter, n_busq, n_final) in busquedas.items():
        print(f"\nBuscando: {nombre}")
        try:
            X_b, y_b = subsample(X_train, y_train, n_busq)

            busqueda = RandomizedSearchCV(
                est,
                params,
                n_iter=int(min(n_iter, tam_espacio(params))),
                scoring=SCORING,
                cv=CV,
                n_jobs=-1,
                random_state=RS,
                error_score=np.nan,
                refit=False,
            )
            busqueda.fit(X_b, y_b)
            
            print(f"  Mejores parámetros: {busqueda.best_params_}")
            print(f"  CV RMSE: {-busqueda.best_score_:.4f} | "
                  f"filas búsqueda: {len(X_b)}")

            # Reentrenar la mejor configuración sobre el subconjunto final
            X_f, y_f = subsample(X_train, y_train, n_final)
            
            modelo = clone(est).set_params(**busqueda.best_params_).fit(X_f, y_f)
            
            print(f"  Entrenamiento final: {len(X_f)} filas")
        except Exception as e:
            print(f"  [ERROR] {nombre} falló y se omite: {type(e).__name__}: {e}")
            continue

        mejores[nombre] = modelo
        resumen.append({
            "Modelo": nombre,
            "CV_RMSE": round(-busqueda.best_score_, 4),
            "Filas_busqueda": len(X_b),
            "Filas_final": len(X_f),
            "Mejores_params": str(busqueda.best_params_),
        })
        cvr = pd.DataFrame(busqueda.cv_results_)
        cv_results[nombre] = pd.DataFrame({
            "params": cvr["params"].astype(str),
            "CV_RMSE": -cvr["mean_test_score"],
            "CV_RMSE_std": cvr["std_test_score"],
            "fit_time": cvr["mean_fit_time"],
        })

    return mejores, pd.DataFrame(resumen), cv_results


#Metricas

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
            n_out = getattr(paso, "n_output_features_", None)
            return int(n_out if n_out is not None else 
    len(paso.get_feature_names_out()))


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

    #PRIMERO CREAR MODELO CON TARGET = DIABETES_RISK_SCORE
    X, y = get_XyRegression(df, target= TARGET, drop_cols=DROP_COLS_SIN_PRUEBAS)
    print(f"Columnas eliminadas de X: {DROP_COLS_SIN_PRUEBAS} | X: {X.shape}")
    # --- Gráficos exploratorios (sobre todos los datos, antes de modelar) ---
    print("\n ======== GRÁFICOS EXPLORATORIOS ======== ")
    rp.plot_target_distribution(y, FIG_DIR, target_name=TARGET)
    rp.plot_target_correlations(X, y, FIG_DIR)
    rp.plot_correlation_heatmap(X, y, FIG_DIR, target_name=TARGET)
    
    
    X_train, X_val, X_test, y_train, y_val, y_test = split_regression(X, y)
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # 1. Búsqueda de hiperparámetros (solo con train)
    print("\n ======== HYPERPARAMETER SEARCH (CV sobre train) ======== ")
    busquedas = crear_busquedas()
    mejores, resumen, cv_results = buscar_hiperparametros(busquedas, X_train, y_train)
    if not mejores:
        raise RuntimeError("Ningún modelo se pudo entrenar")
    print("\n ======== SEARCH SUMMARY ======== ")
    print(resumen.drop(columns=["Mejores_params"]).to_string(index=False))
    resumen.to_csv(os.path.join(RES_DIR, "search_summary.csv"), index=False)

    # 2. Validación: aquí se elige el ganador
    print("\n ======== HYPERPARAMETERS VALIDATION ======== ")
    val = evaluar(mejores, X_val, y_val)
    print(val)
    val.to_csv(os.path.join(RES_DIR, "validation.csv"), index=False)

    ganador = val.loc[val["RMSE"].idxmin(), "Modelo"]
    print(f"\nMejor modelo según RMSE en validación: {ganador}")

    # 3. Test (misma tabla que antes, para el paper)
    print("\n ======== FINAL TEST ======== ")
    test = evaluar(mejores, X_test, y_test)
    print(test)
    test.to_csv(os.path.join(RES_DIR, "test.csv"), index=False)
    print(f"\nResultado en test del modelo seleccionado en validación ({ganador}):")
    print(test[test["Modelo"] == ganador].to_string(index=False))
    
    # 4. Gráficos para el paper
    print("\n ======== GRÁFICOS DE RESULTADOS ======== ")
    top3 = val.nsmallest(3, "RMSE")["Modelo"].tolist()
    rp.plot_hyperparameter_search(cv_results, FIG_DIR)
    rp.plot_model_comparison(val, test, FIG_DIR)
    rp.plot_generalization(resumen, val, test, FIG_DIR)
    rp.plot_time_vs_error(resumen, val, FIG_DIR)
    rp.plot_pred_vs_actual(mejores, top3, X_test, y_test, FIG_DIR, etiqueta="test")
    rp.plot_error_by_target_range(mejores, top3, X_test, y_test, FIG_DIR, etiqueta="test")
    rp.plot_residuals(mejores[ganador], ganador, X_test, y_test, FIG_DIR, etiqueta="test")
    imp = rp.plot_permutation_importance(mejores[ganador], ganador, X_val, y_val, FIG_DIR)
    imp.to_csv(os.path.join(RES_DIR, f"permutation_importance_{ganador.replace(' ', '_')}.csv"),
               index=False)
    print(f"\nFiguras en {FIG_DIR} | tablas en {RES_DIR}")

    # OTRO TARGET
    print("============= MODELO CON TARGET: HBA1C =====================")
    X, y = get_XyRegression(df, target= TARGET_2, drop_cols=DROP_COLS_SIN_PRUEBAS)
    X_train, X_val, X_test, y_train, y_val, y_test = split_regression(X, y)
    print("\n ======== HYPERPARAMETER SEARCH (CV sobre train) ======== ")
    busquedas = crear_busquedas()
    mejores, resumen, cv_results = buscar_hiperparametros(busquedas, X_train, y_train)
    if not mejores:
        raise RuntimeError("Ningún modelo se pudo entrenar")
    print("\n ======== SEARCH SUMMARY ======== ")
    print(resumen.drop(columns=["Mejores_params"]).to_string(index=False))
    resumen.to_csv(os.path.join(RES_DIR, "search_summary.csv"), index=False)
    
    # 2. Validación: aquí se elige el ganador
    print("\n ======== HYPERPARAMETERS VALIDATION ======== ")
    val = evaluar(mejores, X_val, y_val)
    print(val)
    val.to_csv(os.path.join(RES_DIR, "validation.csv"), index=False)
    
    ganador = val.loc[val["RMSE"].idxmin(), "Modelo"]
    print(f"\nMejor modelo según RMSE en validación: {ganador}")
    
    # 3. Test (misma tabla que antes, para el paper)
    print("\n ======== FINAL TEST ======== ")
    test = evaluar(mejores, X_test, y_test)
    print(test)
    test.to_csv(os.path.join(RES_DIR, "test.csv"), index=False)
    print(f"\nResultado en test del modelo seleccionado en validación ({ganador}):")
    print(test[test["Modelo"] == ganador].to_string(index=False))
if __name__ == "__main__":
    main()
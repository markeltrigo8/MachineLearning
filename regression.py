from df_prep2 import split, load_data, get_XyRegression
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR, NuSVR, LinearSVR
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.compose import TransformedTargetRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_log_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from df_prep2 import get_XyRegression, load_data, split_bins


RS = 42
import numpy as np

def n_regresores(modelo, X):
    """Número de regresores que el modelo usa realmente (np.nan si no está definido)."""
    # Desenvolver TransformedTargetRegressor (caso GPR)
    if isinstance(modelo, TransformedTargetRegressor):
        modelo = modelo.regressor_

    # Separar pasos previos y estimador final
    if isinstance(modelo, Pipeline):
        pasos = [p for _, p in modelo.steps[:-1]]
        final = modelo.steps[-1][1]
    else:
        pasos, final = [], modelo

    # Modelos donde R2 ajustado no está bien definido
    if isinstance(final, (SVR, NuSVR, KNeighborsRegressor,
                          DecisionTreeRegressor, GaussianProcessRegressor)):
        return np.nan

    # Modelos con selección de variables: coeficientes distintos de cero
    if isinstance(final, (linear_model.Lasso, linear_model.LassoLars, linear_model.ElasticNet)):
        return int(np.count_nonzero(final.coef_))

    # Polinómicos: columnas generadas por PolynomialFeatures
    for paso in pasos:
        if isinstance(paso, PolynomialFeatures):
            return paso.n_output_features_

    return X.shape[1]
def porcentaje_outliers_y(y):
    # 1. Método MAD (Z-score modificado de Iglewicz y Hoaglin)
    mediana = np.median(y)
    mad = np.median(np.abs(y - mediana))
    z_score_mod = 0.6745 * np.abs(y - mediana) / mad
    outliers_mad = z_score_mod > 3.5

    # 2. Método IQR (Caja y bigotes)
    q1, q3 = np.percentile(y, [25, 75])
    iqr = q3 - q1
    outliers_iqr = (y < (q1 - 1.5 * iqr)) | (y > (q3 + 1.5 * iqr))

    print(f"Outliers en y (método MAD): {np.mean(outliers_mad) * 100:.2f}%")
    print(f"Outliers en y (método IQR): {np.mean(outliers_iqr) * 100:.2f}%")

def crearModelos (X_train, X_test, y_train, X_val):

    X_train_sub = X_train[:10000]
    y_train_sub = y_train[:10000]
    X_train_gpr = X_train[:3000]
    y_train_gpr = y_train[:3000]

    
    linear = linear_model.LinearRegression()
    SGDRegressor = make_pipeline(StandardScaler(), linear_model.SGDRegressor())
    ridge = linear_model.Ridge()
    lasso = linear_model.Lasso(alpha= 0.0001, random_state= RS, selection= "random") #Un alpha tan bajo practicamente hace una linearRegression
    elastic = linear_model.ElasticNet(alpha= 0.0001, l1_ratio= 1)
    ransac = linear_model.RANSACRegressor(residual_threshold= 3.5, min_samples= 0.05) #Hay muy pocos outliers no es un modelo que merezca la pena
    thelsen = linear_model.TheilSenRegressor()
    hubber = make_pipeline(StandardScaler(),linear_model.HuberRegressor(epsilon=1.5, max_iter=1000))
    treereg = DecisionTreeRegressor(max_depth= 7, min_samples_leaf= 5, 
                                    min_samples_split= 10, criterion= "squared_error",
                                    ccp_alpha= 0.001) #Cambio minimo de los resultados con min_samples_leaf y split
    #1. Tu modelo base de grado 2 (referencia: R2 = 0.9666, MAE = 0.481)
    poly_base = make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        linear_model.LinearRegression()
    )

    # 2. Grado 2 escalado + Ridge ligero (controla las 1.081 columnas sin perder variables)
    poly_ridge = make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(),
        linear_model.Ridge(alpha=0.1)
    )

    # 3. Grado 2 escalado + Lasso ligero (elimina solo las interacciones polinómicas inútiles)
    poly_lassolars = make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(),
        linear_model.LassoLars(alpha=0.001)
    )

    quantile = linear_model.QuantileRegressor()
    svr = make_pipeline(StandardScaler(), SVR(C= 30,  kernel= "rbf", gamma= "scale", epsilon= 0.01))
    nu_svr = make_pipeline(StandardScaler(), NuSVR(C=30, kernel="rbf", gamma= "scale", nu= 0.2))
    linear_svr = make_pipeline(StandardScaler(), LinearSVR(C=30, max_iter= 10000, epsilon= 0.01))

    kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)

    gpr_base = make_pipeline(
    StandardScaler(),
    GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=2,   # Evita quedarse atrapado en un mal ajuste del kernel
        normalize_y=False,        # Ya lo normalizamos con TransformedTargetRegressor
        random_state=RS
    )
)

    gpr_optimo = TransformedTargetRegressor(
        regressor=gpr_base,
        transformer=StandardScaler()
    )
    knn = make_pipeline(StandardScaler(), KNeighborsRegressor(weights= "distance", n_jobs= 1, n_neighbors= 5))

    modelos = {
        "Linear":       (linear,     X_test,      X_train,      y_train,     X_val),
        "Ridge":        (ridge,      X_test,      X_train,      y_train,     X_val),
        "Lasso":        (lasso,      X_test,      X_train,      y_train,     X_val),
        "ElasticNet":   (elastic,    X_test,      X_train,      y_train,     X_val),
        "SGDRegressor": (SGDRegressor, X_test,    X_train,      y_train,     X_val),
        "RANSAC":       (ransac,     X_test,      X_train,      y_train,     X_val),
        "TheilSen":     (thelsen,    X_test,      X_train,      y_train,     X_val),
        "Huber":        (hubber,     X_test,      X_train,      y_train,     X_val),
        "Tree":         (treereg,    X_test,      X_train,      y_train,     X_val),
        "Poly base":    (poly_base,  X_test,      X_train,      y_train,     X_val),
        "Poly ridge":   (poly_ridge, X_test,      X_train,      y_train,     X_val),
        "Poly lasso":   (poly_lassolars, X_test,  X_train,      y_train,     X_val),
        "Quantile":   (quantile,X_test,  X_train,      y_train,     X_val),
        "SVR":        (svr,        X_test, X_train_sub, y_train_sub, X_val),
        "NuSVR":      (nu_svr,     X_test, X_train_sub, y_train_sub, X_val),
        "LinearSVR":  (linear_svr, X_test, X_train, y_train, X_val),
        "GPR": (gpr_optimo, X_test, X_train_gpr, y_train_gpr, X_val),
        "KNN":   (knn, X_test,      X_train,      y_train,     X_val),
    }
    print("modelos creados")
    return modelos

def entrenarModelos (modelos):
    for nombre, ( modelo, X_test, X_train, y_train, X_val) in modelos.items():
        entrenarModelo(modelo, X_train, y_train, nombre)

def entrenarModelo(modelo, X_train, y_train, nombre):
    modelo.fit(X_train, y_train)
    print("Modelo: ", nombre, "entrenado")

#validate models for hyperparameters
def validation(modelos, y_val):
    nombres = []
    mape_S = []
    mae_S = []
    rmse_S = []
    msle_S = []
    r2_S = []
    r2_adj = []
    
    for nombre, (  modelo, X_test, X_train, y_train, X_val) in modelos.items():
        y_pred_val = modelo.predict(X_val)         

       

        nombres.append(nombre)
        mae_S.append(mean_absolute_error(y_val, y_pred_val))
        mape_S.append(mean_absolute_percentage_error(y_val, y_pred_val))
        rmse_S.append(root_mean_squared_error(y_val, y_pred_val))
        try:
            msle_S.append(mean_squared_log_error(y_val, y_pred_val))
        except ValueError:
            msle_S.append(np.nan)
        r2_S.append(r2_score(y_val, y_pred_val))
        
        r2_adj.append(adjusted_r2_score(y_val, y_pred_val, n_regresores(modelo, X_val)))

    
    
    resultados = pd.DataFrame({
        "Modelo": nombres,
        "MAE": mae_S,
        "MAPE": mape_S,
        "RMSE": rmse_S,
        "MSLE": msle_S,
        "R2": r2_S,
        "R2_adj": r2_adj
    })
    return resultados
    
def verificarModelos (modelos, y_test):
    nombres = []
    mae_S = []
    mape_S = []
    rmse_S = []
    msle_S = []
    r2_S = []
    r2_adj = []

    for nombre, ( modelo, X_test, X_train, y_train, X_val) in modelos.items():
        y_pred = modelo.predict(X_test)

        nombres.append(nombre)
        mae_S.append(mean_absolute_error(y_test, y_pred))
        mape_S.append(mean_absolute_percentage_error(y_test, y_pred))
        rmse_S.append(root_mean_squared_error(y_test, y_pred))
        msle_S.append(mean_squared_log_error(y_test, y_pred))
        r2_S.append(r2_score(y_test, y_pred))
        r2_adj.append(adjusted_r2_score(y_test, y_pred, n_regresores(modelo, X_test)))
    

    resultados = pd.DataFrame({
        "Modelo": nombres,
        "MAE": mae_S,
        "MAPE": mape_S,
        "RMSE": rmse_S,
        "MSLE": msle_S,
        "R2": r2_S,
        "R2_adj": r2_adj
    })
    return resultados

def adjusted_r2_score(y_true, y_pred, p):
    if np.isnan(p):
        return np.nan
    n = len(y_true)
    if n - p - 1 <= 0:
        return np.nan
    r2 = r2_score(y_true, y_pred)
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)

def main ():
    #Cargar el dataset
    df = load_data(True)

    matriz_corr = df.corr()
    
    #Separar X e y
    X, y = get_XyRegression(df)

    #porcentaje_outliers_y(y)
    #Separar el dataset en train, validation, test

    X_train, X_val, X_test, y_train, y_val, y_test = split_bins(X, y)
    
    #Crear los modelos
    modelos = crearModelos(X_train, X_test, y_train, X_val)
    #Entrenar los modelos
    entrenarModelos(modelos)
    #Verificar los modelos
    print(" ======== HYPERPARAMETERS VALIDATION ======== ")
    validationResult = validation(modelos, y_val)
    print(validationResult)
    print(" ======== FINAL TEST ======== ")
    resultados = verificarModelos(modelos, y_test)
    print(resultados)

if __name__ == "__main__":
    main()
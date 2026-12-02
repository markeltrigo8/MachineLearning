from df_prep2 import split, load_data, get_XyRegression
import df_prep
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
import numpy as np
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, mean_squared_log_error, r2_score
import pandas as pd
from sklearn import linear_model



def crearModelos (X_train, X_test, y_train):
    poly = PolynomialFeatures(degree=2)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    linear = linear_model.LinearRegression()
    ridge = linear_model.Ridge()
    lasso = linear_model.Lasso()
    elastic = linear_model.ElasticNet()
    ransac = linear_model.RANSACRegressor()
    thelsen = linear_model.TheilSenRegressor()
    hubber = linear_model.HuberRegressor()
    treereg = DecisionTreeRegressor()
    polynomial = linear_model.LinearRegression()



    modelos = {
        "Linear":     (linear,     X_test,      X_train,      y_train),
        "Ridge":      (ridge,      X_test,      X_train,      y_train),
        "Lasso":      (lasso,      X_test,      X_train,      y_train),
        "ElasticNet": (elastic,    X_test,      X_train,      y_train),
        "RANSAC":     (ransac,     X_test,      X_train,      y_train),
        "TheilSen":   (thelsen,    X_test,      X_train,      y_train),
        "Huber":      (hubber,     X_test,      X_train,      y_train),
        
        "Tree":       (treereg,    X_test,      X_train,      y_train),
        "Polynomial": (polynomial, X_test_poly, X_train_poly, y_train),
    }
    return modelos




def entrenarYverificarModelos (modelos, y_test):
    nombres = []
    mae_S = []
    mape_S = []
    rmse_S = []
    msle_S = []
    r2_S = []

    for nombre, (modelo, X_test, X_train, y_train) in modelos.items():
        modelo.fit(X_train, y_train)

        y_pred = modelo.predict(X_test)

        nombres.append(nombre)
        mae_S.append(mean_absolute_error(y_test, y_pred))
        mape_S.append(mean_absolute_percentage_error(y_test, y_pred))
        rmse_S.append(root_mean_squared_error(y_test, y_pred))
        msle_S.append(mean_squared_log_error(y_test, y_pred))
        r2_S.append(r2_score(y_test, y_pred))


    resultados = pd.DataFrame({
        "Modelo": nombres,
        "MAE": mae_S,
        "MAPE": mape_S,
        "RMSE": rmse_S,
        "MSLE": msle_S,
        "R2": r2_S,
    })
    return resultados


def main ():
    #Cargar el dataset
    df = load_data(True)
    #Separar X e y
    X, y = get_XyRegression(df)
    #Separar el dataset en train, validation, test
    X_train, X_val, X_test, y_train, y_val, y_test = split(X, y)
    #Entrenar los modelos
    modelos = crearModelos(X_train, X_test, y_train)
    #Verificar los modelos
    resultados = entrenarYverificarModelos(modelos, y_test)
    print(resultados)

if __name__ == "__main__":
    main()
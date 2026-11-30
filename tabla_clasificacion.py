from classification import X, y
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, mean_squared_log_error, r2_score
import pandas as pd
from sklearn import linear_model
rs = 42
train = train_test_split(X, y, random_state=rs, test_size=0.3)
X_train, X_test, y_train, y_test = train

lr_model = linear_model.LinearRegression()
lr_model

lr_model.fit(X_train, y_train)
lr_model

MSE = mean_squared_error(y_test, lr_model.predict(X_test))
print(f"MSE: {MSE}")

RMSE = np.sqrt(MSE)
print(f"RMSE: {RMSE}")

MAE = mean_absolute_error(y_test, lr_model.predict(X_test))
print(f"MAE: {MAE}")

MAPE = mean_absolute_percentage_error(y_test, lr_model.predict(X_test))
print(f"MAPE: {MAPE}")

MSLE = mean_squared_log_error(y_test, lr_model.predict(X_test))
print(f"MSLE: {MSLE}")

R2 = r2_score(y_test, lr_model.predict(X_test))
print(f"R2: {R2}")


x_train, x_test, y_train, y_test = train_test_split(X, y, random_state = rs, test_size=0.3)

#Polinomial funciona distinto
poly = PolynomialFeatures(degree=2)
x_train_poly = poly.fit_transform(x_train)
x_test_poly = poly.transform(x_test)





linear = linear_model.LinearRegression()
ridge = linear_model.Ridge()
lasso = linear_model.Lasso()
elastic = linear_model.ElasticNet()
ransac = linear_model.RANSACRegressor()
thelsen = linear_model.TheilSenRegressor()
hubber = linear_model.HuberRegressor()
svr = SVR()
treereg = DecisionTreeRegressor()
polynomial = linear_model.LinearRegression()



modelos = {
    "Linear":     (linear,     x_test,      x_train,      y_train),
    "Ridge":      (ridge,      x_test,      x_train,      y_train),
    "Lasso":      (lasso,      x_test,      x_train,      y_train),
    "ElasticNet": (elastic,    x_test,      x_train,      y_train),
    "RANSAC":     (ransac,     x_test,      x_train,      y_train),
    "TheilSen":   (thelsen,    x_test,      x_train,      y_train),
    "Huber":      (hubber,     x_test,      x_train,      y_train),
    "SVR":        (svr,        x_test,      x_train,      y_train),
    "Tree":       (treereg,    x_test,      x_train,      y_train),
    "Polynomial": (polynomial, x_test_poly, x_train_poly, y_train),
}



from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
    mean_squared_log_error,
    r2_score,
)

nombres = []
mae_S = []
mape_S = []
rmse_S = []
msle_S = []
r2_S = []

for nombre, (modelo, x_test, x_train, y_train) in modelos.items():
    modelo.fit(x_train, y_train)

    y_pred = modelo.predict(x_test)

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
print(resultados)
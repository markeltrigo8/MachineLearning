import pandas as pd;
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer
 

TARGET_CLASIFICATION = "Diabetes_binary"
TARGET_REGRESSION = "GenHlth"
RS = 42
# Columnas numericas/ordinales a escalar (el resto son binarias)
NUM_COLS = ["BMI", "GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income"]


#Cargar el csv
def load_data (drop_duplicates):
    df = pd.read_csv("./data/diabetes_binary_health_indicators_BRFSS2015.csv")
    if drop_duplicates:
       df = df.drop_duplicates().reset_index(drop= True)
    return df

#FUNCIONES HECHAS CON AYUDA DE LA IA PARA ENTENDER COMO FUNCIONA
#DISCRETIZAR VALORES NUMERICOS POR VALOR
def discretize_quatile(df, columna, discretizador=None):
    df = df.copy()
    if discretizador is None:
        discretizador = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
        df[[columna]] = discretizador.fit_transform(df[[columna]])
    else:
        df[[columna]] = discretizador.transform(df[[columna]])
    return df, discretizador

#DISCRETIZAR VALORES NUMERICOS UNIFORMEMENTE
def discretize_uniform(df, columna, discretizador=None):
    df = df.copy()
    if discretizador is None:
        discretizador = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='uniform')
        df[[columna]] = discretizador.fit_transform(df[[columna]])
    else:
        df[[columna]] = discretizador.transform(df[[columna]])
    return df, discretizador  

#SEPARAR X, y
def get_XyClasification(df):
    X = df.drop(columns=[TARGET_CLASIFICATION])
    y = df[TARGET_CLASIFICATION].astype(int)
    return X, y

def get_XyRegression(df):
    X = df.drop(columns= [TARGET_REGRESSION])
    y=df[TARGET_REGRESSION].astype(int)
    return X,y

#SEPARAR 60% TRAIN, 20% VALIDATION, 20% TEST
def split (X, y):
    X_temp, X_test, y_temp, y_test = train_test_split (X, y, test_size= 0.2, random_state= RS, stratify= y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=RS, stratify= y_temp)
    return X_train, X_val, X_test, y_train, y_val, y_test

def split_regression(X, y, n_bins=10):
    # Bins por cuantiles, solo para estratificar (el target sigue siendo continuo)
    bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")

    X_temp, X_test, y_temp, y_test, bins_temp, _ = train_test_split(
        X, y, bins, test_size=0.2, random_state=RS, stratify=bins
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=RS, stratify=bins_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == "__main__":
    df = load_data(True)
    print(df.shape)
    print(df[TARGET_CLASIFICATION].value_counts(normalize=True) * 100)

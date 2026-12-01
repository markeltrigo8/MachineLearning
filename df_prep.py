import pandas as pd;
from sklearn.model_selection import train_test_split

TARGET_CLASIFICATION = "Diabetes_binary"
RS = 42
# Columnas numericas/ordinales a escalar (el resto son binarias)
NUM_COLS = ["BMI", "GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income"]


#Cargar el csv
def load_data (drop_duplicates = True):
    df = pd.read_csv("./data/diabetes_binary_health_indicators_BRFSS2015.csv")
    if drop_duplicates:
       df = df.drop_duplicates().reset_index(drop= True)
    return df

#SEPARAR X, y
def get_Xy(df):
    X = df.drop(columns=[TARGET_CLASIFICATION])
    y = df[TARGET_CLASIFICATION].astype(int)
    return X, y

#SEPARAR 60% TRAIN, 20% VALIDATION, 20% TEST
def split (X, y):
    X_temp, X_test, y_temp, y_test = train_test_split (X, y, test_size= 0.2, random_state= RS, stratify= y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=RS, stratify= y_temp)
    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    df = load_data()
    print(df.shape)
    print(df[TARGET_CLASIFICATION].value_counts(normalize=True) * 100)

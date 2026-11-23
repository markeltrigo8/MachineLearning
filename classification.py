import numpy as np
import pandas as pd
from limpieza import idealista
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

idealista ["conservation"] = None
# CREATE THE FEATURE THAT WILL BE PREDICTED
def clasification (idealista: pd.DataFrame):
    for indice, fila in idealista.iterrows():
        if (fila["year_built"] >= 2019):
            idealista.at[indice, "conservation"] = "new construction"
        else:
            if(fila["needs renovating"] == True):
                idealista.at[indice, "conservation"] = "reform"
            else:
                idealista.at[indice, "conservation"] = "good state"

clasification(idealista)

print(idealista["conservation"].value_counts(dropna=False))

#MAKE FEATURE SELECTION
y = idealista["conservation"]

X = idealista.drop(columns=[
    "conservation", "year_built", "needs renovating",  # generan la etiqueta
    "adress", "description", "neighborhood", "barrio"           # texto libre / demasiadas categorías
])
X = pd.get_dummies(X, columns=["property_type", "city", "central_heating",
                               "heating_type", "orientation"],
                   drop_first=True)
X = X.astype(float)
X = X.fillna(X.median())


modelo = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000, class_weight="balanced"),
)

sfs_selector = SequentialFeatureSelector(
    modelo,
    n_features_to_select=10,
    direction="forward",
    scoring="f1_macro",
    cv=5,
    n_jobs=-1,
)
sfs_selector.fit(X, y)

print(X.columns[sfs_selector.get_support()].tolist())

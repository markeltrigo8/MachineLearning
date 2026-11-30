import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from limpieza import idealista

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             ConfusionMatrixDisplay, f1_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
N_FEATURES_SFS = 10          # prueba 3, 5, 10, 15... y compara
DROP_NO_YEAR = False         # True: descarta filas sin year_built (no se puede saber si son obra nueva)

# ===============================================================
# 1. TARGET
# ===============================================================
df = idealista.copy()

print("Nulos en year_built:", df["year_built"].isna().sum())
if DROP_NO_YEAR:
    df = df[df["year_built"].notna()].copy()

df["conservation"] = np.select(
    [df["year_built"] >= 2019, df["needs renovating"] == True],
    ["new construction", "reform"],
    default="good state",
)
print(df["conservation"].value_counts(dropna=False))

# ===============================================================
# 2. FEATURES
#    year_built y needs renovating NO entran: definen el target
# ===============================================================
# Precio por m2 (fila a fila, seguro antes del split)
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["sq_m_built"] = pd.to_numeric(df["sq_m_built"], errors="coerce")
df["price_m2"] = df["price"] / df["sq_m_built"]
df["price_m2"] = df["price_m2"].replace([np.inf, -np.inf], np.nan)
df.loc[df["sq_m_built"] <= 0, "price_m2"] = np.nan
df["log_price_m2"] = np.log1p(df["price_m2"])   # reduce el efecto de outliers

print("\nprice_m2 por clase:")
print(df.groupby("conservation")["price_m2"].describe())
print("Nulos en price_m2:", df["price_m2"].isna().sum())

num_cols = ["sq_m_built", "sq_m_floor_area", "n_bedrooms", "bathrooms",
            "floor_y", "log_price_m2"]
bin_cols = ["exterior_x", "lift_x", "terrace", "balcony", "parking",
            "swimming pool", "garden", "air conditioning", "heating"]
cat_cols = ["central_heating", "heating_type", "orientation", "property_type"]

X = df[num_cols + bin_cols + cat_cols].copy()

# Numericas: fuerza a numero
X[num_cols] = X[num_cols].apply(pd.to_numeric, errors="coerce")

# Binarias: comprueba que lo son
for c in bin_cols:
    vals = set(X[c].dropna().unique())
    if not vals <= {True, False, 0, 1}:
        raise ValueError(f"'{c}' no es binaria, valores: {list(vals)[:10]}")
X[bin_cols] = X[bin_cols].astype(float)

# Categoricas: object + np.nan
for c in cat_cols:
    X[c] = X[c].astype("object").where(X[c].notna(), np.nan)

y = df["conservation"]

# ===============================================================
# 3. SPLIT (antes de imputar, escalar o codificar)
# ===============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# ===============================================================
# 4. PREPROCESADO (ajustado solo con train)
# ===============================================================
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), num_cols),
    ("bin", SimpleImputer(strategy="constant", fill_value=0), bin_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]), cat_cols),
])
preprocessor.set_output(transform="pandas")

X_train_prep = preprocessor.fit_transform(X_train)
X_test_prep = preprocessor.transform(X_test)
all_cols = list(X_train_prep.columns)
print("\nColumnas tras el preprocesado:", len(all_cols))

# ===============================================================
# 5. FUNCION DE EVALUACION
# ===============================================================
results = []


def evaluate(model, Xtr, Xte, name, show_report=True, show_cm=False):
    model.fit(Xtr, y_train)
    pred = model.predict(Xte)
    mf1 = f1_score(y_test, pred, average="macro")
    bacc = balanced_accuracy_score(y_test, pred)
    f1_cls = f1_score(y_test, pred, average=None, labels=sorted(y.unique()))
    results.append({"modelo": name, "macro_F1": mf1, "bal_acc": bacc,
                    **{f"F1_{c}": v for c, v in zip(sorted(y.unique()), f1_cls)}})
    print(f"\n=== {name} ===  macro-F1={mf1:.3f} | bal.acc={bacc:.3f}")
    if show_report:
        print(classification_report(y_test, pred, zero_division=0))
    if show_cm:
        ConfusionMatrixDisplay.from_predictions(y_test, pred, xticks_rotation=20)
        plt.title(name)
        plt.tight_layout()
        plt.show()
    return model


# ===============================================================
# 6. SELECCION DE FEATURES (regresion logistica, solo con train)
# ===============================================================
sfs = SequentialFeatureSelector(
    LogisticRegression(max_iter=2000, class_weight="balanced"),
    n_features_to_select=N_FEATURES_SFS,
    direction="forward",
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
)
sfs.fit(X_train_prep, y_train)
selected = X_train_prep.columns[sfs.get_support()].tolist()
print("\nFeatures seleccionadas (SFS + LogReg):", selected)

# ===============================================================
# 7. REGRESION LOGISTICA: seleccionadas vs todas
# ===============================================================
lr = LogisticRegression(max_iter=2000, class_weight="balanced")
evaluate(clone(lr), X_train_prep[selected], X_test_prep[selected],
         f"LogReg - {N_FEATURES_SFS} seleccionadas")
evaluate(clone(lr), X_train_prep, X_test_prep, "LogReg - todas")

# ===============================================================
# 8. RANDOM FOREST: base y comparacion por conjuntos de features
# ===============================================================
rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                            random_state=RANDOM_STATE, n_jobs=-1)

sin_precio = [c for c in all_cols if c != "num__log_price_m2"]

evaluate(clone(rf), X_train_prep[selected], X_test_prep[selected],
         f"RF - {N_FEATURES_SFS} seleccionadas (SFS)")
evaluate(clone(rf), X_train_prep[sin_precio], X_test_prep[sin_precio],
         "RF - todas SIN price_m2", show_report=False)
evaluate(clone(rf), X_train_prep, X_test_prep,
         "RF - todas CON price_m2", show_report=False)

# ===============================================================
# 9. AJUSTE DE HIPERPARAMETROS DEL RF (pipeline completo, CV en train)
# ===============================================================
rf_pipe = Pipeline([
    ("prep", clone(preprocessor)),
    ("rf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
])

param_dist = {
    "rf__n_estimators": [200, 300, 500],
    "rf__max_depth": [None, 5, 10, 20],
    "rf__min_samples_leaf": [1, 3, 5, 10],
    "rf__max_features": ["sqrt", 0.5],
    "rf__class_weight": ["balanced", "balanced_subsample"],
}

search = RandomizedSearchCV(
    rf_pipe, param_dist, n_iter=30, scoring="f1_macro",
    cv=cv, random_state=RANDOM_STATE, n_jobs=1, verbose=1,
)
search.fit(X_train, y_train)          # datos SIN preprocesar: el pipeline lo hace dentro de cada fold

print("\nMejores parametros:", search.best_params_)
print("Macro-F1 CV (train):", round(search.best_score_, 3))

best_pipe = search.best_estimator_
pred = best_pipe.predict(X_test)
mf1 = f1_score(y_test, pred, average="macro")
bacc = balanced_accuracy_score(y_test, pred)
f1_cls = f1_score(y_test, pred, average=None, labels=sorted(y.unique()))
results.append({"modelo": "RF - tuned (todas, pipeline)", "macro_F1": mf1, "bal_acc": bacc,
                **{f"F1_{c}": v for c, v in zip(sorted(y.unique()), f1_cls)}})
print("\n=== RF tuned (test) ===")
print(classification_report(y_test, pred, zero_division=0))
ConfusionMatrixDisplay.from_predictions(y_test, pred, xticks_rotation=20)
plt.title("RF tuned")
plt.tight_layout()
plt.show()

# ===============================================================
# 10. IMPORTANCIA POR PERMUTACION (por variable original, en test)
# ===============================================================
perm = permutation_importance(best_pipe, X_test, y_test, scoring="f1_macro",
                              n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)
print("\nImportancia por permutacion (caida de macro-F1):")
print(imp)

imp.sort_values().plot.barh(figsize=(7, 6))
plt.xlabel("Caida de macro-F1 al permutar")
plt.title("Importancia por permutacion (RF tuned)")
plt.tight_layout()
plt.show()

# ===============================================================
# 11. TABLA RESUMEN
# ===============================================================
summary = pd.DataFrame(results).set_index("modelo").round(3)
print("\n", summary)
summary.to_csv("classification_results.csv")
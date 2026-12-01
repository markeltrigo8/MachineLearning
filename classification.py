"""
Clasificacion de 'conservation' (good state / reform / new construction).

Uso:
  - Desde terminal:  python classification.py
      -> ejecuta solo los pasos activados en STEPS.
  - Desde notebook / consola interactiva:
        from classification import *
        data = prepare_data()
        selected = select_features_sfs(data)
        run_logreg(data, selected, results := [])
      -> ejecutas solo lo que quieras, sin repetir el resto.

Los pasos lentos (SFS y RandomizedSearchCV) se guardan en disco (.cache_classification).
Si cambias los datos (limpieza.py), las features o el preprocesado, pon USE_CACHE = False
una vez o borra la carpeta de cache.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

# ===============================================================
# CONFIGURACION
# ===============================================================
RANDOM_STATE = 42
N_FEATURES_SFS = 10        # prueba 3, 5, 10, 15... y compara
N_ITER_SEARCH = 30         # combinaciones del RandomizedSearchCV
DROP_DUPLICATES = True     # elimina anuncios duplicados ANTES del split
DROP_NO_YEAR = True       # True: descarta filas sin year_built
USE_CACHE = True           # guarda/recupera SFS y busqueda de hiperparametros

# Pasos que se ejecutan al lanzar el script (pon False los que no quieras repetir)
STEPS = {
    "explore": False,
    "explore_missing_year": False,      # diagnosticos de duplicados y air conditioning
    "logreg": True,        # regresion logistica (seleccionadas vs todas)
    "rf_compare": True,    # RF con distintos conjuntos de features
    "tune_rf": True,       # RF con busqueda de hiperparametros (lento)
    "importance": True,    # importancia por permutacion
}

CACHE_DIR = Path(".cache_classification")
CONFIG_TAG = (f"sfs{N_FEATURES_SFS}_it{N_ITER_SEARCH}_dup{int(DROP_DUPLICATES)}"
              f"_yr{int(DROP_NO_YEAR)}_rs{RANDOM_STATE}")

# ---------------------------------------------------------------
# Columnas
# year_built y needs renovating NO entran: definen el target
# ---------------------------------------------------------------
RAW_NUM_COLS = ["sq_m_built", "sq_m_floor_area", "n_bedrooms",
                "bathrooms", "floor_y", "price"]
NUM_COLS = ["sq_m_built", "sq_m_floor_area", "n_bedrooms", "bathrooms",
            "floor_y", "log_price_m2"]
BIN_COLS = ["exterior_x", "lift_x", "terrace", "balcony", "parking",
            "swimming pool", "garden", "air conditioning", "heating"]
CAT_COLS = ["central_heating", "heating_type", "orientation", "property_type"]
PRICE_PREP_COL = "num__log_price_m2"   # nombre tras el preprocesado

# Columnas que identifican un mismo inmueble (para detectar duplicados)
DUP_COLS = ["sq_m_built", "sq_m_floor_area", "n_bedrooms",
            "bathrooms", "floor_y", "price"]


# ===============================================================
# ESTRUCTURA DE DATOS
# ===============================================================
@dataclass
class Data:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_prep: pd.DataFrame
    X_test_prep: pd.DataFrame
    preprocessor: ColumnTransformer
    classes: list


def get_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def cached(name: str, builder):
    """Ejecuta builder() y guarda el resultado; si ya existe en cache, lo carga."""
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{name}_{CONFIG_TAG}.joblib"
    if USE_CACHE and path.exists():
        print(f"[cache] cargando '{name}' desde {path}")
        return joblib.load(path)
    obj = builder()
    joblib.dump(obj, path)
    return obj


# ===============================================================
# 1. CARGA, LIMPIEZA Y TARGET
# ===============================================================
def load_and_clean(drop_duplicates: bool = DROP_DUPLICATES,
                   drop_no_year: bool = DROP_NO_YEAR) -> pd.DataFrame:
    """Copia del dataset, tipos numericos y eliminacion de duplicados."""
    df = idealista.copy()
    n0 = len(df)

    df[RAW_NUM_COLS] = df[RAW_NUM_COLS].apply(pd.to_numeric, errors="coerce")

    if drop_duplicates:
        df = df.drop_duplicates(subset=DUP_COLS)
        print(f"Duplicados eliminados: {n0 - len(df)}")

    print("Nulos en year_built:", df["year_built"].isna().sum())
    if drop_no_year:
        df = df[df["year_built"].notna()]
        print("Filas sin year_built descartadas")

    return df.reset_index(drop=True)


def make_target(df: pd.DataFrame) -> pd.DataFrame:
    """Crea 'conservation' a partir de year_built y needs renovating."""
    df = df.copy()
    df["conservation"] = np.select(
        [df["year_built"] >= 2019, df["needs renovating"] == True],
        ["new construction", "reform"],
        default="good state",
    )
    print("\nDistribucion del target:")
    print(df["conservation"].value_counts(dropna=False))
    return df


def add_price_m2(df: pd.DataFrame) -> pd.DataFrame:
    """Precio por m2 (fila a fila, seguro antes del split) y su version log."""
    df = df.copy()
    df["price_m2"] = df["price"] / df["sq_m_built"]
    df["price_m2"] = df["price_m2"].replace([np.inf, -np.inf], np.nan)
    df.loc[df["sq_m_built"] <= 0, "price_m2"] = np.nan
    df["log_price_m2"] = np.log1p(df["price_m2"])   # reduce el efecto de outliers
    print("Nulos en price_m2:", df["price_m2"].isna().sum())
    return df


# ===============================================================
# 2. DIAGNOSTICOS (opcionales)
# ===============================================================
def explore_duplicates() -> None:
    """Analiza los duplicados en el dataset ORIGINAL (antes de eliminarlos)."""
    df = load_and_clean(drop_duplicates=False, drop_no_year=False)
    df = make_target(df)

    print("\nDuplicados por id:", df["id"].duplicated().sum())
    print("Duplicados por caracteristicas:", df.duplicated(subset=DUP_COLS).sum())

    dup = df.duplicated(subset=DUP_COLS, keep=False)
    print("Filas implicadas (todas las copias):", dup.sum())
    print("\nClase entre duplicados:")
    print(df.loc[dup, "conservation"].value_counts(normalize=True).round(3))
    print("\nClase en todo el dataset:")
    print(df["conservation"].value_counts(normalize=True).round(3))
    print("\nDuplicados incluyendo adress:",
          df.duplicated(subset=DUP_COLS + ["adress"]).sum())


def explore_features(df: pd.DataFrame) -> None:
    """Estadisticas por clase de variables clave (df ya con target y price_m2)."""
    print("\nair conditioning por clase (media y fraccion de nulos):")
    print(df.groupby("conservation")["air conditioning"]
            .agg(["mean", lambda s: s.isna().mean()])
            .rename(columns={"<lambda_0>": "frac_nulos"}))
    print("\nprice_m2 por clase:")
    print(df.groupby("conservation")["price_m2"].describe())

def explore_missing_year() -> None:
    """Compara las filas con y sin year_built para ver si el nulo es aleatorio."""
    # drop_no_year=False es imprescindible: si no, las filas sin año ya estarían descartadas
    df = load_and_clean(drop_no_year=False)
    df = add_price_m2(make_target(df))

    sin_year = df["year_built"].isna().rename("sin_year_built")
    print("\n% sin year_built:", sin_year.mean().round(3))

    df["needs renovating"] = df["needs renovating"].astype(float)
    print("\nMedias por grupo:")
    print(df.groupby(sin_year)[["needs renovating", "price_m2",
                                "sq_m_built", "air conditioning"]].mean().round(3))

    print("\nTipo de inmueble (proporcion por grupo):")
    print(df.groupby(sin_year)["property_type"]
            .value_counts(normalize=True).unstack(0).round(3))
# ===============================================================
# 3. FEATURES, SPLIT Y PREPROCESADO
# ===============================================================
def build_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[NUM_COLS + BIN_COLS + CAT_COLS].copy()

    X[NUM_COLS] = X[NUM_COLS].apply(pd.to_numeric, errors="coerce")

    for c in BIN_COLS:
        vals = set(X[c].dropna().unique())
        if not vals <= {True, False, 0, 1}:
            raise ValueError(f"'{c}' no es binaria, valores: {list(vals)[:10]}")
    X[BIN_COLS] = X[BIN_COLS].astype(float)

    for c in CAT_COLS:
        X[c] = X[c].astype("object").where(X[c].notna(), np.nan)

    return X, df["conservation"]


def build_preprocessor() -> ColumnTransformer:
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUM_COLS),
        ("bin", SimpleImputer(strategy="constant", fill_value=0), BIN_COLS),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CAT_COLS),
    ])
    prep.set_output(transform="pandas")
    return prep


def prepare_data(explore: bool = False) -> Data:
    """Pipeline de datos completo: limpieza -> target -> features -> split -> preprocesado."""
    df = load_and_clean()
    df = make_target(df)          # el target se crea DESPUES de eliminar duplicados
    df = add_price_m2(df)
    if explore:
        explore_features(df)

    X, y = build_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor()
    X_train_prep = preprocessor.fit_transform(X_train)   # fit solo con train
    X_test_prep = preprocessor.transform(X_test)
    print("\nColumnas tras el preprocesado:", X_train_prep.shape[1])

    return Data(X_train, X_test, y_train, y_test, X_train_prep, X_test_prep,
                preprocessor, sorted(y.unique()))


# ===============================================================
# 4. EVALUACION
# ===============================================================
def log_result(results: list, name: str, y_true, pred, classes: list) -> None:
    mf1 = f1_score(y_true, pred, average="macro")
    bacc = balanced_accuracy_score(y_true, pred)
    f1_cls = f1_score(y_true, pred, average=None, labels=classes)
    results.append({"modelo": name, "macro_F1": mf1, "bal_acc": bacc,
                    **{f"F1_{c}": v for c, v in zip(classes, f1_cls)}})
    print(f"\n=== {name} ===  macro-F1={mf1:.3f} | bal.acc={bacc:.3f}")


def evaluate(model, Xtr, Xte, data: Data, name: str, results: list,
             show_report: bool = True, show_cm: bool = False):
    """Entrena con train, evalua en test y guarda el resultado."""
    model.fit(Xtr, data.y_train)
    pred = model.predict(Xte)
    log_result(results, name, data.y_test, pred, data.classes)
    if show_report:
        print(classification_report(data.y_test, pred, zero_division=0))
    if show_cm:
        ConfusionMatrixDisplay.from_predictions(data.y_test, pred, xticks_rotation=20)
        plt.title(name)
        plt.tight_layout()
        plt.show()
    return model


# ===============================================================
# 5. SELECCION DE FEATURES (regresion logistica)
# ===============================================================
def select_features_sfs(data: Data, n_features: int = N_FEATURES_SFS) -> list:
    """SFS forward con regresion logistica, solo con train. Resultado cacheado."""
    def _run():
        sfs = SequentialFeatureSelector(
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            n_features_to_select=n_features,
            direction="forward",
            scoring="f1_macro",
            cv=get_cv(),
            n_jobs=-1,
        )
        sfs.fit(data.X_train_prep, data.y_train)
        return data.X_train_prep.columns[sfs.get_support()].tolist()

    selected = cached("sfs_selected", _run)
    print("\nFeatures seleccionadas (SFS + LogReg):", selected)
    return selected


# ===============================================================
# 6. EXPERIMENTOS
# ===============================================================
def run_logreg(data: Data, selected: list, results: list) -> None:
    """Regresion logistica: features seleccionadas vs todas."""
    lr = LogisticRegression(max_iter=2000, class_weight="balanced")
    evaluate(clone(lr), data.X_train_prep[selected], data.X_test_prep[selected],
             data, f"LogReg - {len(selected)} seleccionadas", results)
    evaluate(clone(lr), data.X_train_prep, data.X_test_prep,
             data, "LogReg - todas", results)


def run_rf_comparison(data: Data, selected: list, results: list) -> None:
    """RF con distintos conjuntos de features (mismo split, mismos hiperparametros)."""
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                random_state=RANDOM_STATE, n_jobs=-1)
    all_cols = list(data.X_train_prep.columns)
    sin_precio = [c for c in all_cols if c != PRICE_PREP_COL]

    evaluate(clone(rf), data.X_train_prep[selected], data.X_test_prep[selected],
             data, f"RF - {len(selected)} seleccionadas (SFS)", results)
    evaluate(clone(rf), data.X_train_prep[sin_precio], data.X_test_prep[sin_precio],
             data, "RF - todas SIN price_m2", results, show_report=False)
    evaluate(clone(rf), data.X_train_prep, data.X_test_prep,
             data, "RF - todas CON price_m2", results, show_report=False)


def tune_rf(data: Data) -> RandomizedSearchCV:
    """RandomizedSearchCV sobre pipeline completo (el preprocesado se ajusta en cada fold)."""
    def _run():
        pipe = Pipeline([
            ("prep", clone(data.preprocessor)),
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
            pipe, param_dist, n_iter=N_ITER_SEARCH, scoring="f1_macro",
            cv=get_cv(), random_state=RANDOM_STATE, n_jobs=1, verbose=1,
        )
        search.fit(data.X_train, data.y_train)   # datos SIN preprocesar
        return search

    search = cached("rf_search", _run)
    print("\nMejores parametros:", search.best_params_)
    print("Macro-F1 CV (train):", round(search.best_score_, 3))
    return search


def evaluate_tuned(search: RandomizedSearchCV, data: Data, results: list) -> None:
    """Evalua en test el mejor RF encontrado."""
    pred = search.best_estimator_.predict(data.X_test)
    log_result(results, "RF - tuned (todas, pipeline)", data.y_test, pred, data.classes)
    print(classification_report(data.y_test, pred, zero_division=0))
    ConfusionMatrixDisplay.from_predictions(data.y_test, pred, xticks_rotation=20)
    plt.title("RF tuned")
    plt.tight_layout()
    plt.show()


def plot_permutation_importance(search: RandomizedSearchCV, data: Data,
                                n_repeats: int = 10) -> pd.Series:
    """Importancia por permutacion sobre las variables ORIGINALES, en test."""
    perm = permutation_importance(
        search.best_estimator_, data.X_test, data.y_test, scoring="f1_macro",
        n_repeats=n_repeats, random_state=RANDOM_STATE, n_jobs=-1,
    )
    imp = pd.Series(perm.importances_mean, index=data.X_test.columns)
    imp = imp.sort_values(ascending=False)
    print("\nImportancia por permutacion (caida de macro-F1):")
    print(imp)

    imp.sort_values().plot.barh(figsize=(7, 6))
    plt.xlabel("Caida de macro-F1 al permutar")
    plt.title("Importancia por permutacion (RF tuned)")
    plt.tight_layout()
    plt.show()
    return imp


def save_summary(results: list, path: str | None = None) -> pd.DataFrame:
    path = path or f"classification_results_{CONFIG_TAG}.csv"
    summary = pd.DataFrame(results).set_index("modelo").round(3)
    print("\n", summary)
    summary.to_csv(path)
    return summary


# ===============================================================
# MAIN: ejecuta solo los pasos activados en STEPS
# ===============================================================
def main() -> None:
    results: list = []

    if STEPS["explore"]:
        explore_duplicates()

    if STEPS["explore_missing_year"]:
        explore_missing_year()

    data = prepare_data(explore=STEPS["explore"])

    if STEPS["logreg"] or STEPS["rf_compare"]:
        selected = select_features_sfs(data)
        if STEPS["logreg"]:
            run_logreg(data, selected, results)
        if STEPS["rf_compare"]:
            run_rf_comparison(data, selected, results)

    if STEPS["tune_rf"] or STEPS["importance"]:
        search = tune_rf(data)
        if STEPS["tune_rf"]:
            evaluate_tuned(search, data, results)
        if STEPS["importance"]:
            plot_permutation_importance(search, data)

    if results:
        save_summary(results)


if __name__ == "__main__":
    main()
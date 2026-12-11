import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.inspection import permutation_importance

DPI = 150
RS = 42
sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  figura guardada: {path}")
    return path


def plot_permutation_importance(modelo, nombre, X, y, out_dir, top_n=15,
                                n_samples=2000, n_repeats=5):
    """Importancia por permutación sobre las variables ORIGINALES: aumento del RMSE
    al barajar cada columna. Sirve para cualquier modelo (también SVR, KNN, GPR)."""
    y = pd.Series(y)
    if len(X) > n_samples:
        idx = X.sample(n=n_samples, random_state=RS).index
        Xs, ys = X.loc[idx], y.loc[idx]
    else:
        Xs, ys = X, y
    r = permutation_importance(modelo, Xs, ys, scoring="neg_root_mean_squared_error",
                               n_repeats=n_repeats, random_state=RS, n_jobs=1)
    imp = pd.DataFrame({"variable": X.columns, "aumento_RMSE": r.importances_mean,
                        "std": r.importances_std}).sort_values("aumento_RMSE", ascending=False)
    top = imp.head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(top) + 2))
    ax.barh(top["variable"], top["aumento_RMSE"], xerr=top["std"], color="tab:blue")
    ax.set(title=f"Importancia por permutación: {nombre}",
           xlabel="Aumento del RMSE al barajar la variable")
    _save(fig, out_dir, f"11_permutation_importance_{nombre.replace(' ', '_')}.png")
    return imp
import pandas as pd

df = pd.read_csv("./data/diabetes_binary_health_indicators_BRFSS2015.csv")

conteo = df['Diabetes_binary'].value_counts()
print(conteo)
porcentajes = df['Diabetes_binary'].value_counts(normalize=True) * 100
print(porcentajes)

print(df.duplicated().sum())

print(df.duplicated(keep=False).sum())


df = pd.read_csv("./data/diabetes_binary_health_indicators_BRFSS2015.csv")

target = "Diabetes_binary"
features = [c for c in df.columns if c != target]

# 1. Combinaciones de features con etiquetas contradictorias
conflictos = df.groupby(features)[target].nunique()
print((conflictos > 1).sum(), "combinaciones de features con etiquetas contradictorias")

# 2. Eliminar duplicados y ver el efecto en el desbalanceo
df_clean = df.drop_duplicates()
print(df.shape, "->", df_clean.shape)
print(df_clean[target].value_counts(normalize=True) * 100)

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def correlationTest (df):
    # 1. Asegúrate de haber codificado 'Sex' (o usar numeric_only=True)
    df['gender'] = df['gender'].map({'Female': 0, 'Male': 1})
    matriz_corr = df.corr(numeric_only= True)

    # 2. Crear una máscara para ocultar la diagonal superior repetida
    mascara = np.triu(np.ones_like(matriz_corr, dtype=bool))

    # 3. Configurar el gráfico con tamaño amplio para 22 columnas
    plt.figure(figsize=(16, 12))

    sns.heatmap(
        matriz_corr,
        mask=mascara,
        annot=True,  # Muestra los valores dentro de cada cuadro
        fmt='.2f',  # 2 decimales
        annot_kws={'size': 8},  # Letra más pequeña para que no se solapen los números
        cmap='coolwarm',  # Azul = correlación negativa, Rojo = positiva
        vmin=-1,
        vmax=1,
        linewidths=0.5,
    )

    plt.title('Matriz de Correlación - Dataset Diabetes', fontsize=16)
    plt.xticks(rotation=45, ha='right')  # Inclina las etiquetas de abajo para leerlas mejor
    plt.tight_layout()  # Ajusta los márgenes automáticamente para que no se corte nada
    plt.show()

def main():
    df = pd.read_csv("data/diabetes_dataset.csv")
    #correlationTest(df)
    import seaborn as sns
    import matplotlib.pyplot as plt
    from scipy import stats

    # Supongamos que tu DataFrame se llama 'df' y la columna 'variable'
    col = 'diabetes_risk_score'

    # 1. Estadísticos descriptivos, asimetría (skew) y curtosis
    print(df[col].describe())
    print(f"Asimetría (Skewness): {df[col].skew():.2f}")
    print(f"Curtosis (Kurtosis): {df[col].kurt():.2f}")

    # 2. Visualización: Histograma + KDE y Boxplot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    sns.histplot(df[col].dropna(), kde=True, ax=axes[0], color='skyblue')
    axes[0].set_title(f'Histograma y KDE de {col}')

    sns.boxplot(x=df[col].dropna(), ax=axes[1], color='lightgreen')
    axes[1].set_title(f'Boxplot de {col}')

    plt.tight_layout()
    plt.show()

    # 3. Test estadístico de normalidad (Shapiro-Wilk)
    # Nota: Shapiro-Wilk funciona mejor con muestras menores a 5000 datos
    stat, p_value = stats.shapiro(df[col].dropna())
    print(f"Test de Shapiro-Wilk: estadístico={stat:.4f}, p-valor={p_value:.4f}")
    if p_value > 0.05:
        print("-> Parece seguir una distribución normal (no se rechaza H0)")
    else:
        print("-> No sigue una distribución normal (se rechaza H0)")

if __name__ == "__main__":
    main() 
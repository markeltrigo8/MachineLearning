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

df = pd.read_csv("data/diabetes_dataset.csv")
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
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
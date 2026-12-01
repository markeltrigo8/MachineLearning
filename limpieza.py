import pandas as pd

# Lectura de todos los csv

idealista = pd.read_csv("IDEALISTA.csv", sep = ",", encoding = "utf-8")
n0 = len(idealista)
idealista = idealista.drop_duplicates().reset_index(drop=True)
print(f"drop_duplicates(): {n0} -> {len(idealista)}")
idealista.head()
trans = pd.read_csv("TRANSPORTS.csv", sep = ",", encoding = "utf-8")

def limpiar(serie):
    return (serie.str.lower()
                 .str.normalize("NFKD")
                 .str.strip())

idealista["barrio"] = limpiar(idealista["neighborhood"])
trans["barrio"] = limpiar(trans["NOM_BARRI"])

# Transportes por barrio
barrios = trans.groupby("barrio")["NOM_CAPA"].unique().map(list).to_dict()
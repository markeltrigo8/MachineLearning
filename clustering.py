import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, adjusted_rand_score, mutual_info_score,v_measure_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, Birch, AgglomerativeClustering
from sklearn.mixture import GaussianMixture

# Cargar ds

data = pd.read_csv("data/diabetes_binary_health_indicators_BRFSS2015.csv")
labels = data.columns
(n_samples, n_features), n_digits = data.shape, np.unique(labels).size
data_scaled = StandardScaler().fit_transform(data)

# Sacar y fit todos los modelos

kmeans =    KMeans(init="k-means++", n_clusters=n_digits, n_init=4).fit(data)
db =        DBSCAN(eps=3.0, min_samples=10, metric='euclidean').fit(data_scaled)
birch =     Birch(threshold=1.7, n_clusters=n_digits).fit(data)
aglom =     AgglomerativeClustering(n_clusters=6, linkage="ward").fit(data)
gauss =     GaussianMixture(n_components=n_digits, covariance_type="full", max_iter=20, random_state=0).fit(data)

models = {"K-means":        {kmeans: []},
          "DBSCAN":         {db: []},
          "Birch":          {birch: []},
          "Agglomerative":  {aglom: []},
          "Gaussian":       {gauss: []}
          }


for name, model_dict in models.items():
    for model, scores_list in model_dict.items():
        # Obtener las etiquetas predichas según el tipo de estimador
        if hasattr(model, "labels_"):
            preds = model.labels_
        else:
            preds = model.fit_predict(data)
        
        # Métricas internas (requieren al menos 2 clusters distintos)
        if len(np.unique(preds)) > 1:
            sil = round(silhouette_score(data, preds))
            ch = round(calinski_harabasz_score(data, preds))
            db_score = round(davies_bouldin_score(data, preds))
        else:
            sil, ch, db_score = np.nan, np.nan, np.nan
            
        # Métricas externas (comparando contra labels reales)
        ari = round(adjusted_rand_score(labels, preds))
        mi = round(mutual_info_score(labels, preds))
        vm = round(v_measure_score(labels, preds))
        
        # Guardar todas las métricas en la lista del diccionario
        scores_list.extend([sil, ch, db_score, ari, mi, vm])

nombres = list(models.keys())
metricas = [list(model_dict.values())[0] for model_dict in models.values()]
sil_S, ch_S, db_S, ari_S, mi_S, vm_S = zip(*metricas)


resultados = pd.DataFrame({
    "Modelo":               nombres,
    "Silhouette":           sil_S,
    "Calinski_Harabasz":    ch_S,
    "Davies_Bouldin":       db_S,
    "Adjusted_Rand":        ari_S,
    "Mutual_Info":          mi_S,
    "V_Measure":            vm_S,
})
print(resultados)
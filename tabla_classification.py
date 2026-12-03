import df_prep2
import warnings
import pandas as pd
from sklearn.naive_bayes import CategoricalNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, precision_score, f1_score, average_precision_score, matthews_corrcoef, roc_auc_score
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Sacar todos los Xs e Ys
X, y = df_prep2.get_XyClasification(df_prep2.load_data(True))
X_train, X_val, X_test, y_train, y_val, y_test = df_prep2.split(X, y)

X_train_discrete, kb_bmi  = df_prep2.discretize_quatile(X_train, "bmi")
X_train_discrete, kb_ment = df_prep2.discretize_uniform(X_train_discrete, "MentHlth")
X_train_discrete, kb_phys = df_prep2.discretize_uniform(X_train_discrete, "PhysHlth")

X_val_discrete, _ = df_prep2.discretize_quatile(X_val, "BMI", kb_bmi)
X_val_discrete, _ = df_prep2.discretize_uniform(X_val_discrete, "MentHlth", kb_ment)
X_val_discrete, _ = df_prep2.discretize_uniform(X_val_discrete, "PhysHlth", kb_phys)

X_test_discrete, _ = df_prep2.discretize_quatile(X_test, "BMI", kb_bmi)
X_test_discrete, _ = df_prep2.discretize_uniform(X_test_discrete, "MentHlth", kb_ment)
X_test_discrete, _ = df_prep2.discretize_uniform(X_test_discrete, "PhysHlth", kb_phys)

# Crear todos los modelos de clasificacion
bayes = CategoricalNB(alpha=0) #Bayes sin laplace
bayes_l = CategoricalNB(alpha=1) # Posible cambiar su hyperparametro
cart_g = DecisionTreeClassifier(criterion="gini", max_depth=5, class_weight="balanced", random_state=42) #Cambiable para optimizar el depth
cart_e = DecisionTreeClassifier(criterion="entropy", max_depth=5, class_weight="balanced", random_state=42) #Cambiable para optimizar el depth
rand_for = RandomForestClassifier(n_estimators=100, max_features=5, class_weight="balanced", random_state=42) #Cambiable para optimizar

#Creacion de diccionario con todos lo modelos y sus variables
modelos = {
    "Bayes":            [bayes, X_train_discrete, X_val_discrete, y_train, y_val, X_test_discrete, y_test],
    "Bayes(Laplace)":   [bayes_l, X_train_discrete, X_val_discrete, y_train, y_val, X_test_discrete, y_test],
    "CART_G":           [cart_g, X_train, X_val, y_train, y_val, X_test, y_test],
    "CART_E":           [cart_e, X_train, X_val, y_train, y_val, X_test, y_test],
    "Random Forest":    [rand_for, X_train, X_val, y_train, y_val, X_test, y_test]
}

# Crear listas de las pruebas
recall = []
precision = []
f1 = []
avg_prec = []
matthews = []
roc_auc = []

# Pruebas para ajustar hyperparametros
for modelo, x_train, x_val, y_train, y_val in modelos.values():
    modelo.fit(x_train, y_train)
    y_val_pred = modelo.predict(x_val)

    recall.append(recall_score(y_test, y_val_pred))
    precision.append(precision_score(y_test, y_val_pred))
    f1.append(f1_score(y_test, y_val_pred))
    avg_prec.append(average_precision_score(y_test, y_val_pred))
    matthews.append(matthews_corrcoef(y_test, y_val_pred))
    roc_auc.append(roc_auc_score(y_test, y_val_pred))

# Crear data frame de los resultados
resultados_hyperparam = pd.DataFrame({
    "Modelo": modelos.keys(),
    "Recall": recall,
    "Precision": precision,
    "F1": f1,
    "Average Precision": avg_prec,
    "Matthews Correlation": matthews,
    "ROC AUC": roc_auc
})

print(resultados_hyperparam)
import df_prep
import warnings
import pandas as pd
from sklearn.naive_bayes import CategoricalNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, precision_score, f1_score, average_precision_score, matthews_corrcoef, roc_auc_score

warnings.filterwarnings("ignore", category=RuntimeWarning)

X, y = df_prep.get_XyClasification(df_prep.load_data(True))
X_train, X_val, X_test, y_train, y_val, y_test = df_prep.split(X, y)

X_train_discrete, kb_bmi  = df_prep.discretize_quatile(X_train, "BMI")
X_train_discrete, kb_ment = df_prep.discretize_uniform(X_train_discrete, "MentHlth")
X_train_discrete, kb_phys = df_prep.discretize_uniform(X_train_discrete, "PhysHlth")

X_test_discrete, _ = df_prep.discretize_quatile(X_test, "BMI", kb_bmi)
X_test_discrete, _ = df_prep.discretize_uniform(X_test_discrete, "MentHlth", kb_ment)
X_test_discrete, _ = df_prep.discretize_uniform(X_test_discrete, "PhysHlth", kb_phys)

bayes = CategoricalNB(alpha=0) #Bayes sin laplace
bayes_l = CategoricalNB(alpha=1) # Posible cambiar su hyperparametro
cart_g = DecisionTreeClassifier(criterion="gini", max_depth=5, class_weight="balanced", random_state=42) #Cambiable para optimizar el depth
cart_e = DecisionTreeClassifier(criterion="entropy", max_depth=5, class_weight="balanced", random_state=42) #Cambiable para optimizar el depth
rand_for = RandomForestClassifier(n_estimators=100, max_features=5, class_weight="balanced", random_state=42) #Cambiable para optimizar

modelos = {
    "Bayes":            [bayes, X_train_discrete, X_test_discrete, y_train, y_test],
    "Bayes(Laplace)":   [bayes_l, X_train_discrete, X_test_discrete, y_train, y_test],
    "CART_G":           [cart_g, X_train, X_test, y_train, y_test],
    "CART_E":           [cart_e, X_train, X_test, y_train, y_test],
    "Random Forest":    [rand_for, X_train, X_test, y_train, y_test]
}

recall = []
precision = []
f1 = []
avg_prec = []
matthews = []
roc_auc = []

for modelo, x_train, x_test, y_train, y_test in modelos.values():
    modelo.fit(x_train, y_train)
    y_pred = modelo.predict(x_test)

    recall.append(recall_score(y_test, y_pred))
    precision.append(precision_score(y_test, y_pred))
    f1.append(f1_score(y_test, y_pred))
    avg_prec.append(average_precision_score(y_test, y_pred))
    matthews.append(matthews_corrcoef(y_test, y_pred))
    roc_auc.append(roc_auc_score(y_test, y_pred))

resultados = pd.DataFrame({
    "Modelo": modelos.keys(),
    "Recall": recall,
    "Precision": precision,
    "F1": f1,
    "Average Precision": avg_prec,
    "Matthews Correlation": matthews,
    "ROC AUC": roc_auc
})

print(resultados)
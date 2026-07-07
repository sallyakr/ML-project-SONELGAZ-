# 🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸
# 🌸  SEGMENTATION ET PREDICTION DE LA CONSOMMATION ELECTRIQUE DES CLEINTS  ET DETECTION D'ANOMALIE (moyenne tension) de SONELGAZ  🌸
# 🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸

#_____________________________ 
import pandas as pd #pour la manipulation des tableaux excel , csv ,...
import numpy as np #pour le calcul numérique 
import matplotlib.pyplot as plt #pour faire des graphes 

#____________________________ 
from sklearn.linear_model import LinearRegression #régression linéaire
from sklearn.neighbors import KNeighborsRegressor  #KNN
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score #pour les métriques
import seaborn as sns  #améliorer la visualisation du clustering
from sklearn.model_selection import train_test_split #diviser les données en train/test.
from sklearn.preprocessing import StandardScaler #pour KNN (normaliser les données)
from sklearn.cluster import KMeans #pour K maeans 
from kneed import KneeLocator #for kmeans pour détecter le k automatically
 

from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import silhouette_score  #métrique de isolation forest et SVM  B-A/max(A,B)
# a DISTANCE MOYENNE avec les points de son propre cluster 
# b distance moyenne avec les points du cluster le plus proche 

# 🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸 Prétraitement des données 🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸

#🌸_________________________ CHARGER LE CLASSEUR EXCEL ET FUSION DES DONNEES
file_path = "dataset.xlsx"
xls = pd.ExcelFile(file_path)
print("Feuilles trouvées :", xls.sheet_names)

dfs = []  # un big dataframe ou on va mettre tous les df de tous les mois

# *****Fusion des feuilles en un seul dataset (optimisé)*****
for sheet in xls.sheet_names:  #boucle pour chaque mois
    df = pd.read_excel(xls, sheet_name=sheet)
    df.columns = df.columns.str.strip()  # enlever les espaces
    df["mois"] = sheet.lower()
    # conversion dès le départ pour éviter répétition
    df['QUANTITE_TOTAL_ACTIF'] = pd.to_numeric(df.get('QUANTITE_TOTAL_ACTIF', 0), errors='coerce').fillna(0) #valeur vide => transform it into Nan
    df['MONTANT_TTC_CHIFFRE'] = pd.to_numeric(df.get('MONTANT_TTC_CHIFFRE', 0), errors='coerce').fillna(0)
    # df['TYPE_SOUTENUE_ENERGIE'] = df.get('TYPE_SOUTENUE_ENERGIE', 'INCONNU').fillna('INCONNU')     don't need it (juste j'ai montré que c'est une variable catégorielle ou on doit mettre 'INCONNU' )
    dfs.append(df) 

data = pd.concat(dfs, ignore_index=True) #pd.concat(dfs) = un seul dataset annuel
print("Shape du dataset final :", data.shape)

# ________________________ SÉLECTION DES COLONNES UTILES
cols_utiles = [
   "Code client",
    "QUANTITE_TOTAL_ACTIF",
    "MONTANT_TTC_CHIFFRE", 
    "mois"
]
data = data[cols_utiles]



print(df.columns)


# _____________________________Prétraitement pour graphiques (Analyse de données)
data_graph = data.copy()
# juste remplacer les NaN pour les graphiques
for col in ["QUANTITE_TOTAL_ACTIF", "MONTANT_TTC_CHIFFRE"]:
    data_graph[col] = data_graph[col].fillna(data_graph[col].median())
# Les graphiques utilisent data_graph

#_____________________________Prétraitement pour les algos de ML
data_ml = data.copy()

#  Gestion des valeurs manquantes
for col in ["QUANTITE_TOTAL_ACTIF", "MONTANT_TTC_CHIFFRE"]:
    data_ml[col] = data_ml[col].fillna(data_ml[col].median())

#  Gestion des outliers (IQR)
for col in ["QUANTITE_TOTAL_ACTIF", "MONTANT_TTC_CHIFFRE"]:
    Q1 = data_ml[col].quantile(0.25)
    Q3 = data_ml[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    # Si la valeur est trop petite, on la remplace par la borne inférieure.ou bien trop garnde par la borne supereieure
    data_ml[col] = np.where(data_ml[col] < lower, lower,
                            np.where(data_ml[col] > upper, upper, data_ml[col]))


"""=
#  🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸 ANALYSE GRAPHIQUE🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸
#🌸___________________ Top des  clients

# supprimer les espaces au début et fin des noms des colonnes (Exemple : " Code client " → "Code client")
data_graph.columns = data_graph.columns.str.strip()

# Calcul du montant moyen par client (pour visualisation)
consommation_moyenne = (
    data_graph
    .groupby('Code client')['MONTANT_TTC_CHIFFRE']
    .mean()
)

top_clients = consommation_moyenne.sort_values(ascending=False).head(50)  #take du plus petit au grans les 50 premiers
# crée des positions numériques [0, 1, 2, ..., 49] pour l’axe X du graphique
x_pos = range(len(top_clients))

# Visualisation
plt.figure(figsize=(15,6))
plt.bar(x_pos, top_clients.values)
plt.xticks(x_pos, top_clients.index, rotation=90)
plt.title("Top 50 clients par montant moyen de consommation")
plt.ylabel("Montant moyen de consommation")
plt.xlabel("Code client")
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()


# 🌸___________________ Évolution de la consommation mensuelle 

# supprimer les espaces au début et fin des noms des colonnes
data_graph.columns = data_graph.columns.str.strip()

# Consommation totale par mois (pour visualisation)
consommation_totale_mois = (
    data_graph
    .groupby('mois')['QUANTITE_TOTAL_ACTIF']
    .sum()
)

# Ordre chronologique des mois
mois_ordre = [
    'janvier', 'fevrier', 'mars', 'avril', 'mai', 'juin',
    'juillet', 'aout', 'septembre', 'octobre', 'novembre'
]

consommation_totale_mois = consommation_totale_mois.reindex(mois_ordre, fill_value=0)  #fill_value=0 → si un mois n’est pas présent dans les données, sa consommation sera 0

# Visualisation
plt.figure(figsize=(12,6))
plt.plot(
    consommation_totale_mois.index,
    consommation_totale_mois.values,
    marker='o',
    linewidth=3
)
plt.fill_between(
    consommation_totale_mois.index,
    consommation_totale_mois.values,
    alpha=0.2
)

plt.title("Évolution de la consommation d'électricité par mois", fontsize=14)
plt.xlabel("Mois")
plt.ylabel("QUANTITE_TOTAL_ACTIF (kWh)")
plt.xticks(rotation=45)
plt.grid(alpha=0.3) #alpha=0.2 → transparence de la couleur

# Annoter les valeurs au-dessus de chaque point
max_val = consommation_totale_mois.values.max()
for i, v in enumerate(consommation_totale_mois.values):
    plt.text(i, v + max_val * 0.01, f"{int(v):,}", ha='center', fontsize=9)

plt.tight_layout()
plt.show()

#  🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸 k_MEANS  Segmentation des clients🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸

# __________________________________________________________________________________________
# ________________🌸 Segmentation simple des clients selon la consommation  K-MEANS 

# ---------------------  Création de data_annuelle ---------------------
data_annuelle = data.groupby("Code client").agg({
    "QUANTITE_TOTAL_ACTIF": "sum",
   
}).reset_index()


print("Shape data_annuelle :", data_annuelle.shape)

# --------------------- Standardisation---------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(
    data_annuelle[["QUANTITE_TOTAL_ACTIF"]]
)


# ---------------------  Méthode du coude pour choix du K---------------------
inertias = []
K_range = range(1, 11)  # Tester K de 1 à 10

for k in K_range:
    kmeans_test = KMeans(n_clusters=k, random_state=42)
    kmeans_test.fit(X_scaled)
    inertias.append(kmeans_test.inertia_)

# --------------------- Détection automatique du coude ---------------------

knee = KneeLocator(K_range, inertias, curve="convex", direction="decreasing") #inertia_ → somme des distances au carré entre chaque point et son centre de cluster
optimal_k = knee.knee
print("K optimal détecté automatiquement :", optimal_k)

# ---------------------  Visualisation du coude avec cercle ---------------------
plt.figure(figsize=(8,5))
plt.plot(K_range, inertias, 'bo-', linewidth=2, label="WCSS")
plt.scatter(optimal_k, inertias[optimal_k-1], s=200, facecolors='none', edgecolors='red', linewidths=2, label=f"K optimal = {optimal_k}")
plt.xlabel("Nombre de clusters K")
plt.ylabel("WCSS (Within-Cluster Sum of Squares)")
plt.title("Méthode du coude – K optimal détecté automatiquement")
plt.grid(alpha=0.3)
plt.legend()
plt.show()

# --------------------- crée les clusters et assigne chaque client à un cluster---------------------
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
data_annuelle["cluster"] = kmeans.fit_predict(X_scaled)

# ---------------------  Labels interprétables ---------------------
centers = kmeans.cluster_centers_.flatten() #centre de chaque cluster
sorted_idx = centers.argsort()  # argsort() → renvoie l’ordre croissant des centres

labels_map = {
    sorted_idx[0]: "Faible",
    sorted_idx[1]: "Moyenne",
    sorted_idx[2]: "Forte"
}
data_annuelle["cluster_label"] = data_annuelle["cluster"].map(labels_map)

# ---------------------  Visualisation des clusters ---------------------
plt.figure(figsize=(14,6))

# Jitter pour éviter la superposition
x_jitter = np.random.normal(
    loc=0,
    scale=0.25,
    size=len(data_annuelle)
)

sns.scatterplot(
    x=np.arange(len(data_annuelle)) ,
    y=data_annuelle["QUANTITE_TOTAL_ACTIF"],
    hue=data_annuelle["cluster_label"],
    palette={"Faible": "#0057A4", "Moyenne": "#F2C300", "Forte": "#FF0000"},
    s=40,
    alpha=0.8
)

plt.title("Segmentation des clients selon la consommation électrique")
plt.ylabel("Consommation moyenne annuelle (kWh)")
plt.xticks([])
plt.grid(alpha=0.3)
plt.legend(title="Cluster")
plt.show()


"""

#  🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸 ALGORITHMES SUPERVISES ( regression linéaire _ KNN)🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸     🌸


# ---------------------  Pivot client x mois ---------------------
# On transforme le dataframe pour avoir une ligne par client et une colonne par mois
pivot = data_ml.pivot_table(
    index="Code client",
    columns="mois",
    values="QUANTITE_TOTAL_ACTIF",
    aggfunc="mean"
)

mois_ordre = [
    "janvier", "fevrier", "mars", "avril", "mai",
    "juin", "juillet", "aout", "septembre", "octobre", "novembre"
]

pivot = pivot.reindex(columns=mois_ordre)
pivot = pivot.fillna(0)

# ---------------------  Features / Target (facteurs/var cible) -------  #X → toutes les colonnes sauf le dernier mois 
#                                                                        → caractères explicatifs pour prédire

                                                                            #  y → la colonne du dernier mois → variable cible
X = pivot.iloc[:, :-1].values
y = pivot.iloc[:, -1].values.reshape(-1, 1)

# ---------------------  Split train / test ---------------------
#Séparation train/test (80/20) pour évaluer les modèles
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------  Standardisation ---------------------
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train)
y_test_scaled = scaler_y.transform(y_test)

# ==================================================
#  🌸 RÉGRESSION LINÉAIRE
# ==================================================
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train_scaled)

y_pred_lr = lr_model.predict(X_test_scaled)

# Graphique Réel vs Prédit (LR)
plt.figure(figsize=(8, 5))
plt.scatter(y_test_scaled, y_pred_lr, alpha=0.6, color="#1E90FF")  #Scatter plot : compare les valeurs réelles et prédites
plt.plot([y_test_scaled.min(), y_test_scaled.max()],
         [y_test_scaled.min(), y_test_scaled.max()],
         'k--', lw=2)
plt.xlabel("Consommation réelle ")
plt.ylabel("Consommation prédite ")
plt.title("Régression Linéaire – Réel vs Prédit")
plt.grid(alpha=0.3)
plt.show()

# ==================================================
#  🌸 KNN
# ==================================================
knn_model = KNeighborsRegressor(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train_scaled.ravel())

y_pred_knn = knn_model.predict(X_test_scaled).reshape(-1, 1)

# Graphique Réel vs Prédit (KNN)
plt.figure(figsize=(8, 5))
plt.scatter(y_test_scaled, y_pred_knn, alpha=0.6, color="#FF8C00")
plt.plot([y_test_scaled.min(), y_test_scaled.max()],
         [y_test_scaled.min(), y_test_scaled.max()],
         'k--', lw=2)
plt.xlabel("Consommation réelle ")
plt.ylabel("Consommation prédite ")
plt.title("KNN – Réel vs Prédit")
plt.grid(alpha=0.3)
plt.show()

# ==================================================
# 🌸 ÉVALUATION DES MODÈLES
# ==================================================
mae_lr = mean_absolute_error(y_test_scaled, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test_scaled, y_pred_lr))
r2_lr = r2_score(y_test_scaled, y_pred_lr)

mae_knn = mean_absolute_error(y_test_scaled, y_pred_knn)
rmse_knn = np.sqrt(mean_squared_error(y_test_scaled, y_pred_knn))
r2_knn = r2_score(y_test_scaled, y_pred_knn)

print("=== Régression Linéaire (normalisée) ===")
print("MAE :", mae_lr)
print("RMSE:", rmse_lr)
print("R²  :", r2_lr)

print("\n=== KNN (normalisé) ===")
print("MAE :", mae_knn)
print("RMSE:", rmse_knn)
print("R²  :", r2_knn)

# ==================================================
# 📊 Tableau de comparaison
# ==================================================
comparison = pd.DataFrame({
    "Modèle": ["Régression Linéaire", "KNN"],
    "MAE": [mae_lr, mae_knn],
    "RMSE": [rmse_lr, rmse_knn],
    "R²": [r2_lr, r2_knn]
})

print("\nComparaison des modèles :")
print(comparison)

# ==================================================
#  Graphe comparatif final
# ==================================================
plt.figure(figsize=(8, 5))
plt.scatter(y_test_scaled, y_pred_lr, alpha=0.6, color="#1E90FF",
            label=f"LR | MAE={mae_lr:.2f}, RMSE={rmse_lr:.2f}, R²={r2_lr:.2f}")
plt.scatter(y_test_scaled, y_pred_knn, alpha=0.6, color="#FF8C00",
            label=f"KNN | MAE={mae_knn:.2f}, RMSE={rmse_knn:.2f}, R²={r2_knn:.2f}")
plt.plot([y_test_scaled.min(), y_test_scaled.max()],
         [y_test_scaled.min(), y_test_scaled.max()],
         'k--', lw=2)
plt.xlabel("Consommation réelle ")
plt.ylabel("Consommation prédite ")
plt.title("Comparaison des modèles de prédiction")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


"""
#  🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸 ALGORITHMES  NON SUPERVISES ( SVM , Isolation forest)🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸🌸

# ------------------------- DÉTECTION Les clients à risque de trafic -------------------------

# Copie du dataset prétraité
df_anomaly = data_ml.copy()

# Tri par client et mois
df_anomaly = df_anomaly.sort_values(by=['Code client', 'mois'])

# Variation mensuelle de consommation
df_anomaly['variation_conso'] = (
    df_anomaly
    .groupby('Code client')['QUANTITE_TOTAL_ACTIF']
    .diff() # différence entre mois i et mois i-1 pour chaque client
    .fillna(0) # premier mois n'a pas de différence, on met 0
)
features = [
    'QUANTITE_TOTAL_ACTIF',
    'MONTANT_TTC_CHIFFRE',
    'variation_conso'
]

X_anomaly = df_anomaly[features]


scaler_anomaly = StandardScaler()
X_scaled = scaler_anomaly.fit_transform(X_anomaly)


#____________________ISOLATION FOREST
iso_forest = IsolationForest(  #IsolationForest repère les points “isolés” qui sont des anomalies.
    n_estimators=150,
    contamination=0.05,  #contamination=0.05 → on considère 5% des clients comme anomalies potentielles.
    random_state=42
)

df_anomaly['iso_result'] = iso_forest.fit_predict(X_scaled) #fit_predict() entraîne et prédit en même temps.
df_anomaly['iso_result'] = df_anomaly['iso_result'].map({
    1: 'Normal',
    -1: 'Risque de trafic'  #Les résultats 1 → normal, -1 → anomalie.
})


#________________________SVM

ocsvm = OneClassSVM(
    kernel='rbf', #Gère des séparations non linéaires entre les données
    gamma='auto', #définit automatically l'influence de chaque point
    nu=0.05  #nu=0.05 indique que 5% des données sont considérées comme des anomalies.
)

df_anomaly['svm_result'] = ocsvm.fit_predict(X_scaled)
df_anomaly['svm_result'] = df_anomaly['svm_result'].map({
    1: 'Normal',
    -1: 'Risque de trafic'
})

plt.figure(figsize=(10,6))
plt.scatter(
    df_anomaly['QUANTITE_TOTAL_ACTIF'],
    df_anomaly['MONTANT_TTC_CHIFFRE'],
    c=(df_anomaly['iso_result'] == 'Risque de trafic'),
    cmap='coolwarm',
    alpha=0.6
)
plt.xlabel("Quantité consommée (QUANTITE_TOTAL_ACTIF)")
plt.ylabel("Montant facturé (MONTANT_TTC_CHIFFRE)")
plt.title("Anomalies détectées par Isolation Forest (les clients à risque de trafic)")
plt.show()

plt.figure(figsize=(10,6))
plt.scatter(
    df_anomaly['QUANTITE_TOTAL_ACTIF'],
    df_anomaly['MONTANT_TTC_CHIFFRE'],
    c=(df_anomaly['svm_result'] == 'Risque de trafic'),
    cmap='coolwarm',
    alpha=0.6
)
plt.xlabel("Quantité consommée (QUANTITE_TOTAL_ACTIF)")
plt.ylabel("Montant facturé (MONTANT_TTC_CHIFFRE)")
plt.title("Anomalies détectées par One-Class SVM (les clients à risque de trafic)")
plt.show()

#   comparaison------------


# ----------------- Calcul des métriques -----------------

iso_labels = (df_anomaly['iso_result'] == 'Risque de trafic').astype(int)
svm_labels = (df_anomaly['svm_result'] == 'Risque de trafic').astype(int)

silhouette_iso = silhouette_score(X_scaled, iso_labels)
silhouette_svm = silhouette_score(X_scaled, svm_labels)

iso_anomalies = iso_labels.sum()
svm_anomalies = svm_labels.sum()

iso_clients = df_anomaly[df_anomaly['iso_result'] == 'Risque de trafic']['Code client'].nunique()
svm_clients = df_anomaly[df_anomaly['svm_result'] == 'Risque de trafic']['Code client'].nunique()

# ----------------- Création du tableau -----------------

columns = ["Modèle", "Silhouette score", "Nombre d'anomalies", "Clients uniques"]
table_data = [
    ["Isolation Forest", f"{silhouette_iso:.3f}", iso_anomalies, iso_clients],
    ["One-Class SVM", f"{silhouette_svm:.3f}", svm_anomalies, svm_clients]
]

# ----------------- Affichage graphique du tableau -----------------

fig, ax = plt.subplots(figsize=(9, 3))
ax.axis('off')

table = ax.table(
    cellText=table_data,
    colLabels=columns,
    cellLoc='center',
    loc='center'
)

# ----------------- Mise en forme  -----------------

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.8)

# Couleurs de l'en-tête
for i in range(len(columns)):
    table[(0, i)].set_facecolor("#40466e")
    table[(0, i)].get_text().set_color("white")

# Couleurs des lignes
table[(1, 0)].set_facecolor("#cce5ff")  # Isolation Forest
table[(2, 0)].set_facecolor("#d4edda")  # SVM

# Mettre en évidence le meilleur silhouette score
if silhouette_iso > silhouette_svm:
    table[(1, 1)].set_facecolor("#90EE90")
else:
    table[(2, 1)].set_facecolor("#90EE90")

plt.title("Comparaison des modèles de détection d'anomalies", pad=10)
plt.show()
# Message explicatif sur le meilleur modèle
if silhouette_iso > silhouette_svm:
    print(" Meilleur modèle : Isolation Forest (Silhouette score plus élevé)")
else:
    print(" Meilleur modèle : One-Class SVM (Silhouette score plus élevé)")



"""




















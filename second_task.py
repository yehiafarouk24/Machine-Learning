import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
df = pd.read_csv("Mall_Customers.csv")
print("✅ Dataset loaded successfully!")
print("Shape:", df.shape)
print(df.head())
df = df.dropna()
df.columns = df.columns.str.strip().str.replace(" ", "_")
X = df[['Annual_Income_(k$)', 'Spending_Score_(1-100)']]
plt.style.use("seaborn-v0_8")
sns.set_palette("Set2")
plt.figure(figsize=(8,5))
sns.scatterplot(x='Annual_Income_(k$)', y='Spending_Score_(1-100)', data=df, s=70)
plt.title("Customers by Income and Spending Score", fontsize=14)
plt.show()
inertia = []
K = range(1, 11)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    inertia.append(kmeans.inertia_)
plt.figure(figsize=(8,5))
plt.plot(K, inertia, 'bo-')
plt.title('Elbow Method - Optimal K')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.show()
optimal_k = 5
print(f"📌 Optimal number of clusters (estimated): {optimal_k}")
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)
print("\nCluster centroids")
print(kmeans.cluster_centers_)
silhouette = silhouette_score(X, df['Cluster'])
print(f"\n✨ Silhouette Score (K-Means): {silhouette:.3f}  (Higher is better)")
plt.figure(figsize=(8,6))
sns.scatterplot(
    x='Annual_Income_(k$)', 
    y='Spending_Score_(1-100)', 
    hue='Cluster', 
    data=df, 
    palette='viridis', 
    s=70
)
plt.title(f"Mall Customer Segments (K-Means, k={optimal_k})", fontsize=14)
plt.legend(title="Cluster")
plt.show()
dbscan = DBSCAN(eps=0.8, min_samples=5)
df['DBSCAN_Cluster'] = dbscan.fit_predict(X)
n_clusters_dbscan = len(set(df['DBSCAN_Cluster'])) - (1 if -1 in df['DBSCAN_Cluster'] else 0)
print(f"\n🔹 DBSCAN found {n_clusters_dbscan} clusters (excluding noise).")
plt.figure(figsize=(8,6))
sns.scatterplot(
    x='Annual_Income_(k$)', 
    y='Spending_Score_(1-100)', 
    hue='DBSCAN_Cluster', 
    data=df, 
    palette='tab10', 
    s=70
)
plt.title("Mall Customer Segments (DBSCAN)", fontsize=14)
plt.legend(title="Cluster")
plt.show()
print("\n✅ Clustering analysis complete!")
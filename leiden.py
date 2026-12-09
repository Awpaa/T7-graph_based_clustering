import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sknetwork.clustering import Leiden, get_modularity

# 1. Data (70.000 x 784)
X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
X = X.astype(np.float32) / 255.0
y = y.astype(int)

# 2. PCA til 50 dimensioner
X_pca = PCA(n_components=50, random_state=0).fit_transform(X)

# 3. kNN-graf (sparse matrix, 70.000 x 70.000)
A = kneighbors_graph(X_pca, n_neighbors=15, mode="connectivity",
                     include_self=False, n_jobs=-1)

# 4. Symmetrisk: der er en kant, hvis i er nabo til j ELLER j er nabo til i
A = A.maximum(A.T).tocsr()

# 5. Leiden
leiden = Leiden(resolution=1.0)
labels = leiden.fit_predict(A)

# 6. Evaluering
print("Antal klynger:", len(np.unique(labels)))
print("Modularity:", get_modularity(A, labels))
print("ARI:", adjusted_rand_score(y, labels))
print("NMI:", normalized_mutual_info_score(y, labels))
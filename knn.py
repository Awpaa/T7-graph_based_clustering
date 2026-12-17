from sklearn.neighbors import kneighbors_graph


def build_knn(X, n_neighbors=10, mode='connectivity'):
    # Build the KNN graph and symmetrize it
    graph = kneighbors_graph(X, n_neighbors=n_neighbors, metric='euclidean', mode=mode)
    graph = graph.maximum(graph.T)
    return graph
from sklearn.neighbors import kneighbors_graph


def distance_to_similarity(graph):
    graph = graph.copy()
    graph.data = 1 / (1 + graph.data)
    return graph


def build_knn(X, n_neighbors=10, mode='similarity'):
    # Build the KNN graph and symmetrize it
    graph_mode = 'distance' if mode == 'similarity' else mode
    graph = kneighbors_graph(X, n_neighbors=n_neighbors, metric='euclidean', mode=graph_mode)
    graph = graph.maximum(graph.T)
    if mode == 'similarity':
        graph = distance_to_similarity(graph)
    return graph

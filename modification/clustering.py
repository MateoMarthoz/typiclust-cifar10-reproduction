from sklearn.cluster import KMeans, MiniBatchKMeans

# Cluster embeddings into n_clusters
def cluster_embeddings(embeddings, n_clusters):
    if hasattr(embeddings, 'numpy'):
        embeddings = embeddings.numpy()
    
    if n_clusters <= 50:
        model = KMeans(n_clusters=n_clusters)
    else:
        model = MiniBatchKMeans(n_clusters=n_clusters)
    
    cluster_labels = model.fit_predict(embeddings)
    return cluster_labels

# Convert array of cluster labels into a dictionary mapping each cluster ID to the indices they contain
def get_clusters_dict(cluster_labels):
    clusters_dict = {}
    for idx, label in enumerate(cluster_labels):
        clusters_dict.setdefault(label, []).append(idx)
    return clusters_dict
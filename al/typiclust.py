import sys
import os

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(root_dir)

import numpy as np
from sklearn.metrics import pairwise_distances
import torch
from al.clustering import cluster_embeddings, get_clusters_dict
from al.representation import load_pretrained, extract_cifar10_embeddings, load_cifar10_data

def tpcrp_selection(initial_labeled, query_budget, max_clusters=500, num_neighbors=20):
    # Load embeddings
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_pretrained(device=device)
    embeddings = extract_cifar10_embeddings(model, device)

    L = set(initial_labeled)
    query_indices = []
    
    # Run clustering once with n_clusters = |L| + query_budget
    n_clusters = min(len(L) + query_budget, max_clusters)
    cluster_labels = cluster_embeddings(embeddings, n_clusters)
    clusters = get_clusters_dict(cluster_labels)
    
    # Only consider clusters with at least 5 points
    valid_clusters = {cid: inds for cid, inds in clusters.items() if len(inds) >= 5}
    if not valid_clusters:
        print("No valid clusters (size >= 5) available.")
        return []
    
    # Iteratively select one point at a time until the query budget is met
    while len(query_indices) < query_budget:
        # Record labelled count and cluster size for each valid cluster
        candidate_clusters = {}
        for cid, inds in valid_clusters.items():
            candidates = [idx for idx in inds if idx not in L]
            if candidates:  
                labeled_count = sum(1 for idx in inds if idx in L)
                candidate_clusters[cid] = {
                    "labeled_count": labeled_count,
                    "cluster_size": len(inds),
                    "candidates": candidates,
                    "all_indices": inds  # keep the full list for distance calculations
                }
        
        # Find the minimum number of labeled examples among candidate clusters
        min_labeled = min(info["labeled_count"] for info in candidate_clusters.values())
        # Among clusters with the minimum labeled count, choose the one with the largest cluster size
        candidate_ids = [cid for cid, info in candidate_clusters.items() if info["labeled_count"] == min_labeled]
        selected_cluster = max(candidate_ids, key=lambda cid: candidate_clusters[cid]["cluster_size"])
        
        # Retrieve the candidate cluster details
        cluster_data = candidate_clusters[selected_cluster]
        all_inds = cluster_data["all_indices"]
        candidates = cluster_data["candidates"]
        
        # Compute pairwise distances for all points in the selected cluster
        cluster_emb = embeddings[all_inds]
        dist_matrix = pairwise_distances(cluster_emb)
        
        # Compute typicality for each candidate in this cluster
        k = min(num_neighbors, len(all_inds) - 1) 
        candidate_typicalities = []
        for candidate in candidates:
            pos = all_inds.index(candidate)  # position of candidate in the cluster
            dists = dist_matrix[pos]
            sorted_dists = np.sort(dists)
            typicality = 1 / np.mean(sorted_dists[1:k+1])
            candidate_typicalities.append(typicality)
        
        # Select the candidate with the highest typicality
        best_candidate = candidates[np.argmax(candidate_typicalities)]
        query_indices.append(best_candidate)
        L.add(best_candidate)
    
    return query_indices
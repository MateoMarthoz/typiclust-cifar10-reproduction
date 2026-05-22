import sys
import os

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(root_dir)

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset

from models.simclr import resnet18, ContrastiveModel
from modification.representation import load_pretrained, load_cifar10_data, extract_cifar10_embeddings
from modification.typiclust import tpcrp_selection
from modification.clustering import cluster_embeddings

from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances

def get_model(num_classes=10):
    backbone = resnet18()
    model = ContrastiveModel(backbone, 'mlp', num_classes)
    return model

def train(model, train_dataset, test_loader, labeled_indices, device,
          epochs=200, batch_size=128):
    # Create a subset for only the labeled indices
    labeled_subset = Subset(train_dataset, labeled_indices)
    train_loader = DataLoader(labeled_subset, batch_size=batch_size, shuffle=True, num_workers=2)

    optimizer = optim.SGD(model.parameters(), lr=0.025, momentum=0.9, nesterov=True)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    model.to(device)
    model.train()

    test_acc = 0
    for epoch in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if (epoch+1) % 25 == 0:
            test_acc = evaluate(model, test_loader, device)
            print(f'Epoch {epoch+1}: Test Accuracy = {test_acc:.4f}')
    return test_acc

def evaluate(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total

def compute_uncertainty(model, indices, train_dataset, device):
    model.eval()
    images_list = []
    for idx in indices:
        image, _ = train_dataset[idx]
        images_list.append(image)
    batch = torch.stack(images_list).to(device)
    with torch.no_grad():
        outputs = model(batch)
        probs = torch.softmax(outputs, dim=1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
    return entropy.cpu().numpy()

def active_selection(labeled_indices, query_budget, model, train_dataset, train_embeddings,
                     device, uncertainty_subset_size=200, n_neighbors=20):
    n_train = len(train_dataset)
    all_indices = np.arange(n_train)
    unlabeled = np.array(list(set(all_indices) - set(labeled_indices)))

    if len(unlabeled) > uncertainty_subset_size:
        sample_indices = np.random.choice(unlabeled, size=uncertainty_subset_size, replace=False)
    else:
        sample_indices = unlabeled

    # Compute uncertainties for the sample indices.
    uncertainties = compute_uncertainty(model, sample_indices, train_dataset, device)
    # Compute the global average uncertainty threshold.
    avg_uncertainty = np.mean(uncertainties)
    
    # Get embeddings for the sampled indices for clustering.
    embeddings_np = train_embeddings.cpu().numpy() if isinstance(train_embeddings, torch.Tensor) else train_embeddings
    sample_embeddings = embeddings_np[sample_indices]
    
    # Cluster the sample embeddings into 'query_budget' clusters.
    kmeans = KMeans(n_clusters=query_budget, random_state=0).fit(sample_embeddings)
    cluster_labels = kmeans.labels_
    
    selected_indices = []
    from sklearn.neighbors import NearestNeighbors

    # Process each cluster.
    for cluster in range(query_budget):
        cluster_mask = (cluster_labels == cluster)
        cluster_indices = sample_indices[cluster_mask]
        if len(cluster_indices) == 0:
            continue

        # Filter candidates in this cluster based on the uncertainty threshold.
        cluster_uncertainties = uncertainties[cluster_mask]
        candidate_mask = cluster_uncertainties > avg_uncertainty
        if np.sum(candidate_mask) == 0:
            # If no candidate exceeds the threshold, fall back to the candidate with highest uncertainty.
            best_candidate_idx = np.argmax(cluster_uncertainties)
            candidate_indices = cluster_indices[best_candidate_idx:best_candidate_idx+1]
        else:
            candidate_indices = cluster_indices[candidate_mask]
        
        # Retrieve candidate embeddings.
        candidate_embeddings = embeddings_np[candidate_indices]
        
        # Compute typicality: average distance to each candidate’s 20 nearest neighbors (excluding self).
        n_neighbors_actual = min(n_neighbors + 1, len(sample_embeddings))
        nbrs = NearestNeighbors(n_neighbors=n_neighbors_actual, algorithm='auto').fit(sample_embeddings)
        distances, _ = nbrs.kneighbors(candidate_embeddings)
        # Exclude the self-distance (first column) and compute the average distance.
        avg_distances = distances[:, 1:].mean(axis=1)
        
        # Select the candidate with the lowest average distance (i.e. most typical).
        best_candidate_local_idx = np.argmin(avg_distances)
        best_candidate_global_idx = int(candidate_indices[best_candidate_local_idx])
        selected_indices.append(best_candidate_global_idx)
    
    return selected_indices

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load CIFAR-10 train and test sets.
    train_dataset, _ = load_cifar10_data()
    _, test_loader = load_cifar10_data(train=False)
    n_train = len(train_dataset)

    # Precompute embeddings using a pretrained model for selection purposes.
    pretrained_model = load_pretrained(device=device)
    train_embeddings = extract_cifar10_embeddings(pretrained_model, device=device)

    # Active Learning parameters.
    n_iterations = 6      
    budget = 50           
    n_repeats = 10        

    alg_acc = np.zeros((n_repeats, n_iterations))
    random_acc = np.zeros((n_repeats, n_iterations))
    mean_alg = np.zeros(n_iterations)
    mean_rand = np.zeros(n_iterations)

    for r in range(n_repeats):
        # Start with no labeled data.
        alg_labeled = []
        random_labeled = []

        for it in range(n_iterations):
            print(f"=== Repeat {r+1}/{n_repeats} | AL Iteration {it+1}/{n_iterations} ===")

            # alg selection.
            if it == 0:
                print('Initial unsupervised selection...')
                new_indices = tpcrp_selection(alg_labeled, budget)
            else:
                print('Active selection based on uncertainty and medoid clustering...')
                # Train a temporary model on current alg labeled set (using fewer epochs for selection).
                new_indices = active_selection(alg_labeled, budget, model, train_dataset,
                                               train_embeddings, device)
            alg_labeled.extend(new_indices)

            # Train a fresh model on the current alg labeled set.
            print(f'Training model on {len(alg_labeled)} alg examples...')
            model = get_model()
            acc_alg = train(model, train_dataset, test_loader, alg_labeled, device)
            alg_acc[r, it] = acc_alg
            alg_perc = alg_acc * 100
            mean_alg[it] = alg_perc[:r+1, it].mean(axis=0)

            # Random selection baseline.
            print('Random selection...')
            unlabeled_random = list(set(range(n_train)) - set(random_labeled))
            new_random = random.sample(unlabeled_random, budget)
            random_labeled.extend(new_random)
            print(f'Training model on {len(random_labeled)} random examples...')
            model_rand = get_model()
            acc_rand = train(model_rand, train_dataset, test_loader, random_labeled, device)
            random_acc[r, it] = acc_rand
            random_perc = random_acc * 100
            mean_rand[it] = random_perc[:r+1, it].mean(axis=0)

            print(f"  alg Acc: {acc_alg:.4f} | Random Acc: {acc_rand:.4f}")
            print("--- AVERAGE ACCURACIES ---")
            print("  alg AVERAGES:", ['{:.4f}'.format(x) for x in mean_alg])
            print("  RANDOM AVERAGES:", ['{:.4f}'.format(x) for x in mean_rand])

    # Plot and save results.
    x_axis = np.arange(1, n_iterations+1) * budget
    plt.figure()
    plt.plot(x_axis, mean_alg, marker='o', color='blue', label='alg Selection')
    plt.plot(x_axis, mean_rand, marker='o', color='red', label='Random')
    plt.xlabel('Cumulative Budget')
    plt.ylabel('Accuracy (%)')
    plt.title('Fully Supervised Framework with alg Active Selection')
    plt.legend()
    os.makedirs('results/modified/fully-supervised', exist_ok=True)
    plt.savefig(f'results/modified/fully-supervised/fully_supervised_alg_{budget}.png')

    np.savetxt(f'results/modified/fully-supervised/alg_acc_{budget}.csv', mean_alg, delimiter=',', fmt='%.4f')
    np.savetxt(f'results/modified/fully-supervised/random_acc_{budget}.csv', mean_rand, delimiter=',', fmt='%.4f')

if __name__ == "__main__":
    main()

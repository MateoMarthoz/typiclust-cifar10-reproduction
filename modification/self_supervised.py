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
from sklearn.cluster import KMeans

from modification.representation import load_pretrained, load_cifar10_data, extract_cifar10_embeddings
from modification.typiclust import tpcrp_selection

def train_linear_classifier(train_embeddings, train_labels, test_embeddings, test_labels, labeled_indices, device, epochs=400):
    model = nn.Linear(512, 10).to(device)
    optimizer = optim.SGD(model.parameters(), lr=2.5)
    criterion = nn.CrossEntropyLoss()

    features = train_embeddings[labeled_indices].to(device)
    labels = train_labels[labeled_indices].to(device)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        if (epoch+1) % 50 == 0:
            acc = evaluate(model, test_embeddings, test_labels, device)
            print(f'Epoch {epoch+1}: Test Accuracy = {acc:.4f}')

    test_acc = evaluate(model, test_embeddings, test_labels, device)
    return model, test_acc

def evaluate(model, test_embeddings, test_labels, device):
    model.eval()
    with torch.no_grad():
        outputs = model(test_embeddings.to(device))
        _, preds = torch.max(outputs, dim=1)
        correct = (preds == test_labels.to(device)).sum().item()
        total = test_labels.size(0)
    return correct / total

def active_selection(labeled_indices, query_budget, model, train_embeddings, device, n_neighbors=20):
    # Get indices of unlabeled data
    all_indices = np.arange(train_embeddings.shape[0])
    unlabeled = np.array(list(set(all_indices) - set(labeled_indices)))
    
    # Compute uncertainty (entropy) for all unlabeled examples using the current model
    model.eval()
    with torch.no_grad():
        outputs = model(train_embeddings[unlabeled].to(device))
        probs = torch.softmax(outputs, dim=1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
    entropy_np = entropy.cpu().numpy()
    
    # Compute the global average uncertainty threshold
    avg_uncertainty = np.mean(entropy_np)
    
    selected_indices = []
    embeddings_unlabeled = train_embeddings[unlabeled].cpu().numpy()
    kmeans = KMeans(n_clusters=query_budget, random_state=0).fit(embeddings_unlabeled)
    cluster_labels = kmeans.labels_
    for cluster in range(query_budget):
        cluster_mask = (cluster_labels == cluster)
        cluster_indices = unlabeled[cluster_mask]

        # Filter candidates in the cluster by uncertainty threshold
        cluster_entropies = entropy_np[cluster_mask]
        candidate_mask = cluster_entropies > avg_uncertainty
        candidate_indices = cluster_indices[candidate_mask]

        candidate_embeddings = train_embeddings[candidate_indices].cpu().numpy()
        from sklearn.neighbors import NearestNeighbors
        nbrs = NearestNeighbors(n_neighbors=min(n_neighbors + 1, len(unlabeled)), algorithm='auto').fit(embeddings_unlabeled)
        distances, _ = nbrs.kneighbors(candidate_embeddings)
        avg_distances = distances[:, 1:].mean(axis=1)
        best_candidate_idx = np.argmin(avg_distances)
        best_global_idx = int(candidate_indices[best_candidate_idx])
        selected_indices.append(best_global_idx)
    
    return selected_indices

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset, _ = load_cifar10_data()
    test_dataset, _ = load_cifar10_data(train=False)

    # Load pretrained SimCLR and extract embeddings
    model_pretrained = load_pretrained(device=device)
    train_embeddings = extract_cifar10_embeddings(model_pretrained, device=device)
    train_labels = torch.tensor(train_dataset.targets)
    test_embeddings = extract_cifar10_embeddings(model_pretrained, train=False, device=device)
    test_labels = torch.tensor(test_dataset.targets)

    # Active learning setup
    n_iterations = 6  
    budget = 10       
    n_repeats = 10
    n_train = len(train_embeddings)

    tpcrp_acc = np.zeros((n_repeats, n_iterations))
    random_acc = np.zeros((n_repeats, n_iterations))
    mean_tpcrp = np.zeros(n_iterations)
    mean_rand = np.zeros(n_iterations)

    for repeat in range(n_repeats):
        tpcrp_labeled = []
        random_labeled = []

        for it in range(n_iterations):
            print(f"=== Repeat {repeat+1}/{n_repeats} | AL Iteration {it+1}/{n_iterations} ===")
            
            # TPCRP Selection
            if it == 0:
                print('Selecting initial TPCRP examples...')
                tpcrp_new = tpcrp_selection(tpcrp_labeled, query_budget=budget)
            else:
                print('Selecting additional TPCRP examples using active selection...')
                tpcrp_new = active_selection(tpcrp_labeled, query_budget=budget, model=trained_model, train_embeddings=train_embeddings, device=device)
            
            tpcrp_labeled.extend(tpcrp_new)
            print(f'Training linear classifier on {len(tpcrp_labeled)} TPCRP examples')
            trained_model, acc_tpcrp = train_linear_classifier(train_embeddings, train_labels, test_embeddings, test_labels, tpcrp_labeled, device)
            tpcrp_acc[repeat, it] = acc_tpcrp
            mean_tpcrp[it] = tpcrp_acc[:repeat+1, it].mean(axis=0) * 100

            print('Selecting random examples...')
            remaining = list(set(range(n_train)) - set(random_labeled))
            rand_new = random.sample(remaining, budget)
            random_labeled.extend(rand_new)
            print(f'Training linear classifier on {len(random_labeled)} Random examples')
            _, acc_rand = train_linear_classifier(train_embeddings, train_labels, test_embeddings, test_labels, random_labeled, device)
            random_acc[repeat, it] = acc_rand
            mean_rand[it] = random_acc[:repeat+1, it].mean(axis=0) * 100

            print(f"  TPCRP Acc: {acc_tpcrp:.4f} | Random Acc: {acc_rand:.4f}")
            print("--- AVERAGE ACCURACIES ---")
            print("  TPCRP AVERAGES:", ['{:.4f}'.format(x) for x in mean_tpcrp])
            print("  RANDOM AVERAGES:", ['{:.4f}'.format(x) for x in mean_rand])

    # Plot results
    iterations = np.arange(1, n_iterations + 1) * budget

    plt.figure()
    plt.plot(iterations, mean_tpcrp, marker='o', color='blue', label='TPCRP Selection')
    plt.plot(iterations, mean_rand, marker='o', color='red', label='Random')
    plt.xlabel('Cumulative Budget')
    plt.ylabel('Accuracy (%)')
    plt.title('Fully Supervised with Self-Supervised Embedding')
    plt.legend()
    os.makedirs('results/modified/modification/self-supervised', exist_ok=True)
    plt.savefig('results/modified/modification/self-supervised/mod.png')

    np.savetxt('results/modified/self-supervised/mod_tpcrp_acc.csv', mean_tpcrp, delimiter=',', fmt='%.4f')
    np.savetxt('results/modified/self-supervised/mod_rand_acc.csv', random_acc, delimiter=',', fmt='%.4f')

if __name__ == '__main__':
    main()
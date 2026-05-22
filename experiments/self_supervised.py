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

from al.representation import load_pretrained, load_cifar10_data, extract_cifar10_embeddings
from al.typiclust import tpcrp_selection

def train_linear_classifier(train_embeddings, train_labels, test_embeddings, test_labels, labeled_indices, device, epochs=400):
    model = nn.Linear(512, 10).to(device)
    optimizer = optim.SGD(model.parameters(), lr=2.5)
    criterion = nn.CrossEntropyLoss()

    features = train_embeddings[labeled_indices].to(device)
    labels = train_labels[labeled_indices].to(device)

    test_acc = 0
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    
        if (epoch+1) % 50 == 0:
            test_acc = evaluate(model, test_embeddings, test_labels, device)
            print(f'Epoch {epoch+1}: Test Accuracy = {test_acc}')

    return test_acc

def evaluate(model, test_embeddings, test_labels, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        outputs = model(test_embeddings.to(device))
        _, preds = torch.max(outputs, dim=1)
        correct += (preds == test_labels.to(device)).sum().item()
        total += test_labels.size(0)
    return correct / total

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset, _ = load_cifar10_data()
    test_dataset, _ = load_cifar10_data(train=False)

    # Load pretrained SimCLR and extract embeddings
    model = load_pretrained(device=device)
    train_embeddings = extract_cifar10_embeddings(model, device=device)
    train_labels = torch.tensor(train_dataset.targets)
    test_embeddings = extract_cifar10_embeddings(model, train=False, device=device)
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

            # TPCRP
            print('Selecting TPCRP examples...')
            tpcrp_new = tpcrp_selection(tpcrp_labeled, query_budget=budget)
            tpcrp_labeled.extend(tpcrp_new)
            print(f'Training linear classifier on {len(tpcrp_labeled)} TPCRP examples')
            acc_tpcrp = train_linear_classifier(train_embeddings, train_labels, test_embeddings, test_labels, tpcrp_labeled, device)
            tpcrp_acc[repeat, it] = acc_tpcrp
            mean_tpcrp[it] = tpcrp_acc[:repeat+1, it].mean(axis=0) * 100

            # Random
            print('Selecting random examples...')
            remaining = list(set(range(n_train)) - set(random_labeled))
            rand_new = random.sample(remaining, budget)
            random_labeled.extend(rand_new)
            print(f'Training linear classifier on {len(random_labeled)} Random examples')
            acc_rand = train_linear_classifier(train_embeddings, train_labels, test_embeddings, test_labels, random_labeled, device)
            random_acc[repeat, it] = acc_rand
            mean_rand[it] = random_acc[:repeat+1, it].mean(axis=0) * 100

            print(f"  TPCRP Acc: {acc_tpcrp:.4f} | Random Acc: {acc_rand:.4f}")
            print("--- AVERAGE ACCURACIES ---")
            print("  TPC-RP AVERAGES:", ['{:.4f}'.format(x) for x in mean_tpcrp])
            print("  RANDOM AVERAGES:", ['{:.4f}'.format(x) for x in mean_rand])

    # Plot results
    
    iterations = np.arange(1, n_iterations + 1) * budget
    
    plt.figure()
    plt.plot(iterations, mean_tpcrp, marker='o', color='blue', label='TPC-RP Selection')
    plt.plot(iterations, mean_rand, marker='o', color='red', label='Random')
    plt.xlabel('Cumulative Budget')
    plt.ylabel('Accuracy (%)')
    plt.title('Fully Supervised with Self-Supervised Embedding')
    plt.legend()
    os.makedirs('results/self_supervised', exist_ok=True)
    os.makedirs('results/self_supervised/csv', exist_ok=True)
    plt.savefig('results/self-supervised/self_supervised.png')

    np.savetxt(f'results/self-supervised/tpcrp_acc.csv', mean_tpcrp, delimiter=',', fmt='%.4f')
    np.savetxt(f'results/self-supervised/random_acc.csv', mean_rand, delimiter=',', fmt='%.4f')

    print(f'Results saved in results/ directory')

if __name__ == '__main__':
    main()
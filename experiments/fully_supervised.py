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
import statistics

from al.representation import load_cifar10_data
from models.simclr import resnet18, ContrastiveModel
from al.typiclust import tpcrp_selection

def get_model(num_classes=10):
    backbone = resnet18()
    model = ContrastiveModel(backbone, 'mlp', num_classes)
    return model

def train(model, train_dataset, test_loader, labeled_indices, device,
                           epochs=200, batch_size=128):
    # Create a subset of only the labeled indices
    labeled_subset = Subset(train_dataset, labeled_indices)
    train_loader = DataLoader(labeled_subset, batch_size=batch_size, shuffle=True, num_workers=2)

    # Optimizer and scheduler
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
            print(f'Epoch {epoch+1}: Test Accuracy = {test_acc}')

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

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load Cifar-10 (train and test)
    train_dataset, _ = load_cifar10_data()
    _, test_loader = load_cifar10_data(train=False)
    n_train = len(train_dataset)

    # Active Learning setup
    n_iterations = 6
    budget = 10
    n_repeats = 10

    tpcrp_acc = np.zeros((n_repeats, n_iterations))
    random_acc = np.zeros((n_repeats, n_iterations))
    mean_tpcrp = np.zeros(n_iterations)
    mean_rand = np.zeros(n_iterations)
    std_tpcrp = np.zeros(n_iterations)
    std_rand = np.zeros(n_iterations)

    for r in range(n_repeats):
        # Start with no labeled data
        tpcrp_labeled = []
        random_labeled = []

        for it in range(n_iterations):
            print(f"=== Repeat {r+1}/{n_repeats} | AL Iteration {it+1}/{n_iterations} ===")

            # TPC-RP queries
            print('TPC-RP selection...')
            new_tpcrp = tpcrp_selection(
                initial_labeled=tpcrp_labeled,
                query_budget=budget
            )
            tpcrp_labeled.extend(new_tpcrp)

            # Train a new ResNet-18
            print(f'Training model on {len(tpcrp_labeled)} examples')
            model_tpcrp = get_model()
            acc_tpcrp = train(model_tpcrp, train_dataset, test_loader, tpcrp_labeled, device)
            tpcrp_acc[r, it] = acc_tpcrp
            tpcrp_perc = tpcrp_acc * 100
            mean_tpcrp[it] = tpcrp_perc[:r+1, it].mean(axis=0)
            std_tpcrp[it] = statistics.stdev(tpcrp_perc[:r+1, it].mean(axis=0))

            print('Random selection...')
            # Random queries
            unlabeled = list(set(range(n_train)) - set(random_labeled))
            new_random = random.sample(unlabeled, budget)
            random_labeled.extend(new_random)

            # Train new ResNet-18
            print(f'Training model on {len(random_labeled)} examples')
            model_rand = get_model()
            acc_rand = train(model_rand, train_dataset, test_loader, random_labeled, device)
            random_acc[r, it] = acc_rand
            random_perc = random_acc * 100
            mean_rand[it] = random_perc[:r+1, it].mean(axis=0)
            std_tpcrp[it] = statistics.stdev(random_perc[:r+1, it].mean(axis=0))

            print(f"  TPC-RP Acc: {acc_tpcrp:.4f} | Random Acc: {acc_rand:.4f}")
            print("--- AVERAGE ACCURACIES ---")
            print("  TPC-RP AVERAGES:", ['{:.4f}'.format(x) for x in mean_tpcrp])
            print("  RANDOM AVERAGES:", ['{:.4f}'.format(x) for x in mean_rand])

    # Plot results
    x_axis = np.arange(1, n_iterations+1) * budget

    plt.figure()
    plt.plot(x_axis, mean_tpcrp, marker='o', color='blue', label='TPC-RP')
    plt.plot(x_axis, mean_rand, marker='o', color='red', label='Random')
    plt.xlabel('Cumulative Budget')
    plt.ylabel('Accuracy (%)')
    plt.title('Fully Supervised Framework')
    plt.legend()
    os.makedirs('results/fully-supervised', exist_ok=True)
    os.makedirs('results/fully-supervised/csv', exist_ok=True)
    plt.savefig(f'results/fully-supervised/fully_supervised_{budget}.png')

    np.savetxt(f'results/fully-supervised/csv/tpcrp_acc_{budget}.csv', mean_tpcrp, delimiter=',', fmt='%.4f')
    np.savetxt(f'results/fully-supervised/csv/random_acc_{budget}.csv', mean_rand, delimiter=',', fmt='%.4f')

    print(f'Results saved in results/ directory')

if __name__ == "__main__":
    main()

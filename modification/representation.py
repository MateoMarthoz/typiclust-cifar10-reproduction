import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from models.simclr import resnet18, ContrastiveModel

def load_pretrained(model_path='models/simclr_cifar-10.pth', device='cpu'):
    # Build the model architecture
    backbone = resnet18()
    model = ContrastiveModel(backbone)
    
    # Load the state dictionary
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    
    model.to(device)
    model.eval()
    return model.backbone

def load_cifar10_data(batch_size=128, train=True, download=True, root='./data'):
    if train:
        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.4914, 0.4822, 0.4465],
                                [0.2023, 0.1994, 0.2010])
        ])
        dataset = datasets.CIFAR10(root=root, train=True, transform=transform, download=download)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.4914, 0.4822, 0.4465],
                                [0.2023, 0.1994, 0.2010])
        ])
        dataset = datasets.CIFAR10(root=root, train=False, transform=transform, download=download)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return dataset, loader

def extract_cifar10_embeddings(model, train=True, device='cpu'):
    split = 'train' if train else 'test'
    save_path = f'embeddings/cifar10_{split}_embeddings.npy'
    
    if os.path.exists(save_path):
        print(f"Loading CIFAR-10 {split} embeddings from {save_path}")
        embeddings = np.load(save_path)
    else:
        print(f"Computing CIFAR-10 {split} embeddings")    
        # Load CIFAR-10 data
        _, data_loader = load_cifar10_data(train=train)

        model.to(device)
        model.eval()
        embeddings_list = []
        with torch.no_grad():
            for images, _ in data_loader:
                images = images.to(device)
                embeddings = model.forward(images)
                embeddings = F.normalize(embeddings, dim=1)
                embeddings_list.append(embeddings.cpu())
        embeddings = torch.cat(embeddings_list, dim=0)
        np.save(save_path, embeddings)
    return torch.from_numpy(embeddings)
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def demo_sprint1():
    print("--- Sprint 1: Data Preparation & Pipeline ---")
    
    print("\n1. Initializing Transforms (Normalization)")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    print("\n2. Loading CIFAR-10 Dataset (Checking Local Cache)...")
    train_dataset = datasets.CIFAR10('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10('./data', train=False, download=True, transform=transform)
    
    print("\n3. Verifying Dataset Integrity")
    print(f"Training Set Size: {len(train_dataset)} images (Expected: 50000)")
    print(f"Testing Set Size:  {len(test_dataset)} images (Expected: 10000)")
    
    classes = train_dataset.classes
    print(f"Classes found ({len(classes)}): {', '.join(classes)}")
    
    print("\n4. Creating DataLoaders (Batching & Shuffling)")
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    print("Fetching one batch from train_loader...")
    data, target = next(iter(train_loader))
    
    print(f"Batch Image Tensor Shape: {list(data.shape)} -> [Batch Size, Channels, Height, Width]")
    print(f"Batch Target Tensor Shape: {list(target.shape)} -> [Batch Size]")
    
    print(f"Min pixel value after norm: {data.min():.4f}")
    print(f"Max pixel value after norm: {data.max():.4f}")
    
    print("\n[SUCCESS] Data Pipeline Ready.")

if __name__ == '__main__':
    demo_sprint1()

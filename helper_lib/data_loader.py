import torch
from torchvision import datasets, transforms

def get_data_loader(data_dir, batch_size=32, train=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = datasets.MNIST(
        data_dir,
        train=train,
        download=True,
        transform=transform
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train
    )

    return loader

def get_cifar10_loader(data_dir, batch_size=128, train=True, flip=True):
    """CIFAR-10 at its native 32x32 resolution, normalized to [-1, 1] (for generative models)."""
    from model.cifar_data import CIFAR10Parquet

    steps = [transforms.RandomHorizontalFlip()] if (train and flip) else []
    transform = transforms.Compose(steps + [
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    dataset = CIFAR10Parquet(data_dir, train=train, transform=transform)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=train, drop_last=train)

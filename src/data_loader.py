from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset
import torch


def get_dataloaders(data_dir="data", batch_size=32, val_split=0.2, seed=42):
    """
    Returns (train_loader, val_loader) with:
    - Strong augmentation on the training set
    - Clean resize-only transform on the validation set
    - Reproducible split via a fixed seed
    """

    # ---- Transforms ----
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # ---- Dataset ----
    full_dataset = datasets.ImageFolder(root=f"{data_dir}/train")

    # Reproducible split
    generator = torch.Generator().manual_seed(seed)
    n = len(full_dataset)
    val_size = int(val_split * n)
    train_size = n - val_size
    train_idx, val_idx = random_split(
        range(n), [train_size, val_size], generator=generator
    )

    # Apply separate transforms via Subset wrappers
    train_dataset = _TransformSubset(full_dataset, list(train_idx), train_transform)
    val_dataset   = _TransformSubset(full_dataset, list(val_idx),   val_transform)

    print(f"Train images : {len(train_dataset)}")
    print(f"Val images   : {len(val_dataset)}")
    print(f"Classes      : {full_dataset.classes}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=False)

    return train_loader, val_loader


# ---- Helper --------------------------------------------------------
class _TransformSubset(torch.utils.data.Dataset):
    """Applies a transform to a subset of a dataset without touching the rest."""
    def __init__(self, base_dataset, indices, transform):
        self.base = base_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, label = self.base[self.indices[idx]]
        if self.transform:
            img = self.transform(img)
        return img, label

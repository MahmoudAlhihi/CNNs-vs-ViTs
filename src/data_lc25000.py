import os
import random
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def create_lc25000_splits(
        raw_root : str,
        small_root : str,
        samples_per_class : int = 200,
        train_ratio : float = 0.7,
        val_ratio : float = 0.15,
        test_ratio : float = 0.15,
        seed:int = 42
):
    raw_root = Path(raw_root)
    small_root= Path(small_root)

    class_dirs = {
    "LUNG_BENIGN" : raw_root / "lung_image_sets" /"lung_n" ,
    "LUNG_ADENOCARCINOMAS" : raw_root/ "lung_image_sets" / "lung_aca" ,
    "LUNG_SQUAMOUS" : raw_root / "lung_image_sets" / "lung_scc" ,
    "COLON_BENIGN" : raw_root / "colon_image_sets" / "colon_n",
    "COLON_ADENOCARCINOMAS" : raw_root /  "colon_image_sets" / "colon_aca" ,
}
    small_root.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        for cls in class_dirs.keys():
            (small_root / split/ cls).mkdir(parents = True, exist_ok = True)

    def split_list(items, train_r, val_r, test_r):
        random.shuffle(items)
        n=len(items)
        n_train = int(n*train_r)
        n_val = int(n*val_r)
        return items[:n_train], items[n_train:n_train+n_val], items[n_train+n_val:]
    
    random.seed(seed)

    for cls, cls_path in class_dirs.items():
        files =[
            cls_path / f
            for f in os.listdir(cls_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]


        selected_images = random.sample(files, samples_per_class)

        train_imgs, val_imgs, test_imgs = split_list(
            selected_images, train_ratio, val_ratio, test_ratio
        )

        print(f"{cls}: Train {len(train_imgs)}, Val {len(val_imgs)}, Test {len(test_imgs)}")

        for subset, subset_imgs in [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]:
            for img in subset_imgs:
                dst = small_root / subset / cls / img.name
                shutil.copy(img, dst)
    
    print(f"Subset created at: {small_root}")
    return small_root


def compute_channel_stats(data_root: str, img_size: int = 224, batch_size: int = 32):
    data_root = Path(data_root)
    train_dir = data_root / "train"

    basic_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    train_dataset = datasets.ImageFolder(root=train_dir, transform=basic_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size = batch_size,
        shuffle=False,
        num_workers = 2,
    )

    n_pixels = 0
    channel_sum = torch.zeros(3)
    channel_sum_sq = torch.zeros(3)

    for images, _ in train_loader:
        b, c, h, w = images.shape
        pixels_per_batch = b * h * w

        channel_sum += images.sum(dim=[0,2,3])
        channel_sum_sq += (images ** 2).sum(dim=[0,2,3])
        n_pixels += pixels_per_batch

    mean = channel_sum / n_pixels
    std = torch.sqrt(channel_sum_sq / n_pixels - mean **2)

    print("Train mean:", mean)
    print("Train std:" , std)

    return mean.tolist(), std.tolist()

def create_dataloaders(
    small_root: str,
    img_size: int = 224,
    batch_size: int = 32,
    mean=None,
    std=None,
):
    small_root = Path(small_root)
    train_dir = small_root / "train"
    val_dir = small_root / "val"
    test_dir = small_root / "test"

    if mean is None or std is None:
        raise ValueError("mean and std must be provided. Run compute_channel_stats first.")

    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.RandomResizedCrop(size=img_size, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])  
    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=eval_transform)
    test_dataset = datasets.ImageFolder(root=test_dir, transform=eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    class_names = train_dataset.classes
    print("Classes:", class_names)
    print("Train size:", len(train_dataset))
    print("Val size:", len(val_dataset))
    print("Test size:", len(test_dataset))

    return train_loader, val_loader, test_loader, class_names
## LC25000 Data Pipeline

This repo does **not** include the original LC25000 dataset due to size.

To reproduce this experiment:
1. Download the LC25000 dataset 
2. place it under:

    'Medical_Datasets/lung_colon_image_set/'

    with the follwing structure:
   - `lung_image_sets/lung_n`
   - `lung_image_sets/lung_aca`
   - `lung_image_sets/lung_scc`
   - `colon_image_sets/colon_n`
   - `colon_image_sets/colon_aca`

3. Run:

```python
from src.data_lc25000 import create_lc25000_splits, compute_channel_stats, create_dataloaders

raw_root = "Medical_Datasets/lung_colon_image_set"
small_root = "Medical_Datasets/lc1000"

subset_root = create_lc25000_splits(raw_root, small_root)
mean, std = compute_channel_stats(subset_root)
train_loader, val_loader, test_loader, class_names = create_dataloaders(subset_root, mean=mean, std=std)
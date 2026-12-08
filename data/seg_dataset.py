"""Shared dataset class for every dataset in the project.

Every split CSV has the columns: image_path, mask_path, site, patient_id, split.
Paths in the CSV are relative to `root` (the folder the dataset zip was extracted to).
Grey images (MRI) are repeated to 3 channels by PIL's convert("RGB").
"""
import os

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.v2 as T
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)   # ImageNet stats (encoder is ImageNet-initialised)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_split(csv, split=None, sites=None, patients=None,
               exclude_sites=(), exclude_patients=()):
    """Filter the split CSV. All filters are optional."""
    df = pd.read_csv(csv)
    if split is not None:
        df = df[df.split.isin([split] if isinstance(split, str) else split)]
    if sites is not None:
        df = df[df.site.isin(sites)]
    if patients is not None:
        df = df[df.patient_id.isin(patients)]
    if exclude_sites:
        df = df[~df.site.isin(exclude_sites)]
    if exclude_patients:
        df = df[~df.patient_id.isin(exclude_patients)]
    return df.reset_index(drop=True)


def forget_mask(df, request):
    """Boolean mask of rows that belong to a forget request.
    request: {"type": "site", "sites": [...]} or {"type": "patient", "patients": [...]}"""
    if request["type"] == "site":
        return df.site.isin(request["sites"])
    if request["type"] == "patient":
        return df.patient_id.isin(request["patients"])
    raise ValueError(f"unknown request type {request['type']}")


def build_augment():
    """Flips, rotation up to 15 degrees, mild brightness/contrast. Masks use nearest interpolation."""
    return T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.1, contrast=0.1),   # applied to the image only, never the mask
    ])


class SegDataset(Dataset):
    def __init__(self, df, root, size=256, augment=False, return_index=False):
        self.df = df.reset_index(drop=True)
        self.root, self.size = root, size
        self.aug = build_augment() if augment else None
        self.return_index = return_index

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(os.path.join(self.root, r.image_path)).convert("RGB")
        msk = Image.open(os.path.join(self.root, r.mask_path)).convert("L")
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BILINEAR)
            msk = msk.resize((self.size, self.size), Image.NEAREST)

        x = tv_tensors.Image(torch.from_numpy(np.array(img)).permute(2, 0, 1))         # uint8 [3,H,W]
        y = tv_tensors.Mask(torch.from_numpy((np.array(msk) > 127).astype(np.uint8))[None])
        if self.aug is not None:
            x, y = self.aug(x, y)

        x = (x.as_subclass(torch.Tensor).float() / 255.0 - MEAN) / STD
        y = y.as_subclass(torch.Tensor).float()
        return (x, y, i) if self.return_index else (x, y)

"""CXRDataset (колишній main.MIMICDataset): читає JPG за `jpg_path`, повертає (image, labels[14])."""

import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from mediscan.constants import LABELS


class MIMICDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform
        self.labels = list(LABELS)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_path = os.path.join(self.image_dir, row["jpg_path"])

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Не вдалося знайти фото: {img_path}")

        # Захист від обрізаних/пошкоджених JPEG (cv2 не кидає None на них!)
        h, w = image.shape[:2]
        if h < 100 or w < 100:
            raise ValueError(f"Підозріло мале/бите зображення: {img_path} ({h}x{w})")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        labels_arr = row[self.labels].values.astype(np.float32)
        labels_tensor = torch.tensor(labels_arr)

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        return image, labels_tensor


CXRDataset = MIMICDataset  # нова назва з docs/REFACTOR_PLAN.md

from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset


class MetFaceProcessed(Dataset):
    def __init__(self, root="processed"):
        self.root = Path(root)
        self.files = sorted(list(self.root.glob("*.png")))
        self.tf = T.Compose([T.ToTensor()])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        return self.tf(img)

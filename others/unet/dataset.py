import cv2
import torch
from torch.utils.data import Dataset

class CrackDataset(Dataset):
    def __init__(self, img_paths, mask_paths, size=(512, 512)):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.size = size

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.img_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(self.mask_paths[idx], 0)

        # ⭐ 统一 resize
        img = cv2.resize(img, self.size)
        mask = cv2.resize(mask, self.size, interpolation=cv2.INTER_NEAREST)

        # to tensor
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0).float() / 255.0

        return img, mask
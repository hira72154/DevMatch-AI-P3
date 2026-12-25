"""Custom PyTorch Dataset for the repository table."""
import torch
from torch.utils.data import Dataset


class RepoDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)  # features: decimals
        self.y = torch.tensor(y, dtype=torch.long)     # class labels: 0 or 1

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]
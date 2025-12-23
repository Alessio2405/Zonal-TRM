from __future__ import annotations
import torch
from torch.utils.data import Dataset


class CopyTokensDataset(Dataset):
    # Toy dataset: input is random tokens; target is identical (copy).
    def __init__(self, n_samples: int, seq_len: int, vocab_size: int, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randint(0, vocab_size, (n_samples, seq_len), generator=g)
        self.y = self.x.clone()

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

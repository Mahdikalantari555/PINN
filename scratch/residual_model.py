"""Residual (physics-guided) model: 1-layer GRU h=32, L=30. Physics-guided/residual, NOT a true PINN."""
import torch, torch.nn as nn
import numpy as np

class ResidualModel(nn.Module):
    def __init__(self, in_dim=6, h=32):
        super().__init__()
        self.gru = nn.GRU(in_dim, h, num_layers=1, batch_first=True)
        self.ndvi_head = nn.Linear(h, 1)
        self.bio_head = nn.Linear(h, 1)
        self.fw_head = nn.Linear(h, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        z = out[:, -1, :]
        ndvi = torch.sigmoid(self.ndvi_head(z).squeeze(-1))
        bio = torch.relu(self.bio_head(z).squeeze(-1))
        fw = torch.sigmoid(self.fw_head(z).squeeze(-1))
        return ndvi, bio, fw

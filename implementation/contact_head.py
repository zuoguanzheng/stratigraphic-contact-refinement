"""Position-head architecture and masked batching. No weights or loaders."""
import numpy as np
import torch
from torch import nn


class ContactHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(174, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU())
        self.local = nn.Sequential(nn.Linear(128, 32), nn.SiLU(), nn.Linear(32, 1))
        self.absent = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, valid, keep):
        e = self.encoder(x)
        base = e[torch.arange(len(e)), keep]
        mean = (e * valid[:, :, None]).sum(dim=1) / valid.sum(dim=1, keepdim=True)
        maximum = e.masked_fill(~valid[:, :, None], -torch.inf).amax(dim=1)
        summary = torch.cat((base, mean, maximum), dim=-1)
        rows = self.local(torch.cat((e, summary[:, None, :].expand(-1, e.shape[1], -1)), dim=-1)).squeeze(-1)
        return torch.cat((rows.masked_fill(~valid, -torch.inf), self.absent(summary)), dim=-1)


def batch(groups, depths):
    width = max(len(g.support) for g in groups)
    values = np.zeros((len(groups), width, 174), np.float32)
    valid = np.zeros((len(groups), width), bool)
    anchor = np.empty(len(groups), np.int64)
    for i, g in enumerate(groups):
        values[i, :len(g.support)] = g.values
        valid[i, :len(g.support)] = True
        anchor[i] = g.actions[g.keep]
    return tuple(torch.from_numpy(a) for a in (values, valid, anchor))

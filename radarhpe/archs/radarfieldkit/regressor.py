# From the RadarFieldKit repository (radarfieldkit/regressor.py, MIT License), unchanged:
# https://github.com/DandongExpress/RadarFieldKit
"""The only learned part: one network of linear layers per profile, from box sums to joints.

Every box is embedded by the same small MLP. A few mixing layers then exchange information between boxes and between channels, and
the MLP of the paper (512, 256 and 128 hidden units) gives the joints. ``BoxMixer`` is trained with PyTorch; ``Regressor`` runs the
same weights with NumPy only. The amount of work is the same for every input.
"""

from __future__ import annotations

import numpy as np

HIDDEN = (512, 256, 128)


def normalise(sums):
    """Box sums [..., N_q, values] -> logarithms relative to the mean of the frame, in units of its spread. Empty boxes give 0."""
    full = sums > 1e-6 * sums.max((-2, -1), keepdims=True)
    x = np.log(np.where(full, sums, 1))
    n = np.maximum(full.sum((-2, -1), keepdims=True), 1)
    x = np.where(full, x - x.sum((-2, -1), keepdims=True) / n, 0)
    return (x / np.sqrt((x * x).sum((-2, -1), keepdims=True) / n + 1e-6)).astype(np.float32)


def build(queries, values, joints, width=64, layers=3, mix=128, expand=2, dropout=0.1, head_dropout=0.2):
    """-> BoxMixer. PyTorch is only imported here. ``mix`` and ``expand * width``: hidden units of the two halves of a mixing layer"""
    import torch
    from torch import nn

    def two(inputs, hidden, outputs):
        return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, outputs), nn.Dropout(dropout))

    class Mixing(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1, self.boxes = nn.LayerNorm(width), two(queries, mix, queries)
            self.norm2, self.channels = nn.LayerNorm(width), two(width, expand * width, width)

        def forward(self, x):
            x = x + self.boxes(self.norm1(x).transpose(1, 2)).transpose(1, 2)
            return x + self.channels(self.norm2(x))

    class BoxMixer(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Sequential(nn.Linear(values, 2 * width), nn.ReLU(), nn.Linear(2 * width, width))
            self.place = nn.Parameter(torch.randn(1, queries, width) * 0.02)
            self.mixing = nn.ModuleList([Mixing() for _ in range(layers)])
            self.norm = nn.LayerNorm(width)
            head, n = [nn.Dropout(head_dropout)], queries * width
            for h in HIDDEN:
                head += [nn.Linear(n, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(head_dropout)]
                n = h
            self.head = nn.Sequential(*head, nn.Linear(n, 3 * joints))
            self.register_buffer("mean", torch.zeros(joints, 3))
            self.register_buffer("std", torch.ones(joints, 3))

        def forward(self, x):
            """normalised box sums [B, N_q, values] -> [B, joints, 3] in mm"""
            x = self.embed(x) + self.place
            for layer in self.mixing:
                x = layer(x)
            y = self.head(self.norm(x).flatten(1)).float()
            return y.view(len(y), -1, 3) * self.std + self.mean

    return BoxMixer()


class Regressor:
    """Trained weights without PyTorch. Batch normalisation is merged into the linear layers."""

    def __init__(self, weights):
        self.w = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        self.layers = sum(k.endswith("norm1.weight") for k in self.w)

    def _linear(self, name, x):
        return x @ self.w[name + ".weight"] + self.w[name + ".bias"]

    def _norm(self, name, x):
        x = x - x.mean(-1, keepdims=True)
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * self.w[name + ".weight"] + self.w[name + ".bias"]

    def _two(self, name, x, last=3):
        return self._linear(f"{name}.{last}", np.maximum(self._linear(name + ".0", x), 0))

    def __call__(self, sums):
        """Box sums [N_q, values] or [N, N_q, values] -> [..., joints, 3] in mm"""
        x = self._two("embed", normalise(sums), 2) + self.w["place"]
        for i in range(self.layers):
            m = f"mixing.{i}."
            x = x + self._two(m + "boxes", self._norm(m + "norm1", x).swapaxes(-1, -2)).swapaxes(-1, -2)
            x = x + self._two(m + "channels", self._norm(m + "norm2", x))
        x = self._norm("norm", x)
        x = x.reshape(*x.shape[:-2], -1)
        for i in (1, 5, 9):
            x = np.maximum(self._linear(f"head.{i}", x), 0)
        return self._linear("head.13", x).reshape(*x.shape[:-1], -1, 3) * self.w["std"] + self.w["mean"]

    @classmethod
    def from_torch(cls, net):
        s = {k: v.detach().float().cpu().numpy() for k, v in net.state_dict().items() if not k.endswith("num_batches_tracked")}
        for i in (1, 5, 9):  # batch normalisation follows each hidden layer of the head
            n, linear = f"head.{i + 1}.", f"head.{i}."
            scale = s.pop(n + "weight") / np.sqrt(s.pop(n + "running_var") + 1e-5)
            s[linear + "bias"] = (s[linear + "bias"] - s.pop(n + "running_mean")) * scale + s.pop(n + "bias")
            s[linear + "weight"] = s[linear + "weight"] * scale[:, None]
        s["place"] = s["place"][0]
        return cls({k: v.T if k.endswith("weight") and v.ndim == 2 else v for k, v in s.items()})

    def save(self, path):
        np.savez(path, **self.w)

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls({k: f[k] for k in f.files})

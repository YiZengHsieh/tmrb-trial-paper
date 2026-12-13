"""Small PyTorch CNN that treats the four 8x8 HD-sEMG grids as a 4-channel image."""
import numpy as np
import torch
from torch import nn


class _Net(nn.Module):
    def __init__(self, out):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(16),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 16, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, out))

    def forward(self, x):
        return self.f(x)


class CNNRegressor:
    def __init__(self, gidx, epochs=40, lr=2e-3, seed=0):
        self.gidx, self.epochs, self.lr, self.seed = gidx, epochs, lr, seed

    def _img(self, X):
        Z = (np.log(X + 1e-6) - self.mu_) / self.sd_
        return torch.tensor(Z[:, self.gidx], dtype=torch.float32)  # (N, 4, 8, 8)

    def fit(self, X, Y):
        torch.manual_seed(self.seed)
        L = np.log(X + 1e-6)
        self.mu_, self.sd_ = L.mean(0), L.std(0) + 1e-6
        xi, yt = self._img(X), torch.tensor(Y, dtype=torch.float32)
        self.net_ = _Net(Y.shape[1])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
        n = len(xi)
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            self.net_.train()
            for i in range(0, n, 128):
                b = perm[i:i + 128]
                opt.zero_grad()
                loss = ((self.net_(xi[b]) - yt[b]) ** 2).mean()
                loss.backward()
                opt.step()
        return self

    def predict(self, X):
        self.net_.eval()
        with torch.no_grad():
            return self.net_(self._img(X)).numpy()

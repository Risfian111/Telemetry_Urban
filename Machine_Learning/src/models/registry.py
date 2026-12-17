"""Kandidat model ML. Semua punya interface sama:

    est.fit(X, y, X_val=None, y_val=None) -> est
    est.predict(X) -> ndarray (n, n_targets)

Scaler X dan Y disimpan DI DALAM objek model → training dan inference pasti pakai scaler yang sama
(akar masalah model lama: scaler training ≠ scaler inference ≠ scaler GA).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn


class LinearModel:
    name = "linear"

    def __init__(self, **_):
        self.pipe = make_pipeline(StandardScaler(), LinearRegression())

    def fit(self, X, y, X_val=None, y_val=None):
        self.pipe.fit(X, y)
        return self

    def predict(self, X):
        return np.asarray(self.pipe.predict(X)).reshape(len(X), -1)


class HGBModel:
    name = "hgb"

    def __init__(self, seed: int = 42, **params):
        base = HistGradientBoostingRegressor(random_state=seed, **params)
        self.model = MultiOutputRegressor(base)

    def fit(self, X, y, X_val=None, y_val=None):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return np.asarray(self.model.predict(X)).reshape(len(X), -1)


class _Net(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: list[int]):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU()]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MLPModel:
    """MLP PyTorch dengan scaler X & Y internal dan early stopping pada run validasi."""
    name = "mlp"

    def __init__(self, hidden=(64, 64), epochs=60, batch_size=512, lr=1e-3,
                 weight_decay=1e-4, patience=8, seed: int = 42, **_):
        self.hidden, self.epochs, self.batch_size = list(hidden), epochs, batch_size
        self.lr, self.weight_decay, self.patience, self.seed = lr, weight_decay, patience, seed
        self.sx, self.sy = StandardScaler(), StandardScaler()
        self.net: _Net | None = None
        self.history: list[dict[str, float]] = []

    def fit(self, X, y, X_val=None, y_val=None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        Xs = torch.tensor(self.sx.fit_transform(X), dtype=torch.float32)
        ys = torch.tensor(self.sy.fit_transform(y), dtype=torch.float32)
        has_val = X_val is not None and len(X_val) > 0
        if has_val:
            Xv = torch.tensor(self.sx.transform(X_val), dtype=torch.float32)
            yv = torch.tensor(self.sy.transform(y_val), dtype=torch.float32)
        self.net = _Net(X.shape[1], y.shape[1], self.hidden)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()
        best, best_state, bad = np.inf, None, 0
        for ep in range(self.epochs):
            self.net.train()
            perm = rng.permutation(len(Xs))
            tot = 0.0
            for i in range(0, len(perm), self.batch_size):
                idx = torch.as_tensor(perm[i:i + self.batch_size])
                opt.zero_grad()
                loss = loss_fn(self.net(Xs[idx]), ys[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(idx)
            rec = {"epoch": ep, "train_loss": tot / len(Xs)}
            if has_val:
                self.net.eval()
                with torch.no_grad():
                    vl = loss_fn(self.net(Xv), yv).item()
                rec["val_loss"] = vl
                if vl < best - 1e-5:
                    best, bad = vl, 0
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                else:
                    bad += 1
            self.history.append(rec)
            if has_val and bad >= self.patience:
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def predict(self, X):
        with torch.no_grad():
            out = self.net(torch.tensor(self.sx.transform(X), dtype=torch.float32)).numpy()
        return self.sy.inverse_transform(out)


def make_model(name: str, cfg_models: dict[str, Any], seed: int):
    if name == "linear":
        return LinearModel()
    if name == "hgb":
        return HGBModel(seed=seed, **cfg_models.get("hgb", {}))
    if name == "mlp":
        return MLPModel(seed=seed, **cfg_models.get("mlp", {}))
    raise ValueError(f"Model tidak dikenal: {name}")

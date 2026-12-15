"""Motion-feature MLP: training (fit/validation) and scoring.

Returns a probability in [0, 1] with decision threshold 0.5. Model file: mlp.pt (this folder).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from wastewatch import config
from algorithms.common.features import MOTION_DIM, motion_features
from algorithms.common.metrics import binary_metrics, selection_key

MLP_PATH = Path(__file__).resolve().parent / "mlp.pt"

MLP_CANDIDATES = [
    dict(hidden=[64, 32], dropout=0.55, lr=8e-4, weight_decay=0.05, batch=20, epochs=40, patience=10),
    dict(hidden=[128, 64, 32], dropout=0.50, lr=5e-4, weight_decay=0.01, batch=16, epochs=40, patience=10),
    dict(hidden=[80, 40], dropout=0.55, lr=5e-4, weight_decay=0.05, batch=16, epochs=40, patience=10),
]


def build_mlp(hidden, dropout, input_dim=MOTION_DIM):
    from torch import nn
    layers, d = [], input_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def train_mlp(x_fit, y_fit, x_val, y_val) -> dict:
    import torch
    from torch import nn
    mean, std = x_fit.mean(axis=0, keepdims=True), x_fit.std(axis=0, keepdims=True) + 1e-6
    xf = torch.tensor((x_fit - mean) / std, dtype=torch.float32)
    yf = torch.tensor(y_fit, dtype=torch.float32)
    xv = torch.tensor((x_val - mean) / std, dtype=torch.float32)
    results, best = [], None
    for params in MLP_CANDIDATES:
        torch.manual_seed(config.SEED)
        gen = torch.Generator().manual_seed(config.SEED)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xf, yf), batch_size=params["batch"],
                                             shuffle=True, generator=gen)
        model = build_mlp(params["hidden"], params["dropout"])
        opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
        loss_fn = nn.BCEWithLogitsLoss()
        cand, stale = None, 0
        for epoch in range(1, params["epochs"] + 1):
            model.train()
            for bx, by in loader:
                opt.zero_grad()
                loss_fn(model(bx).squeeze(-1), by).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                scores = torch.sigmoid(model(xv).squeeze(-1)).numpy()
            m = binary_metrics(y_val, scores)
            if cand is None or selection_key(m) > selection_key(cand[1]):
                cand = ({k: v.detach().clone() for k, v in model.state_dict().items()}, m, epoch, scores)
                stale = 0
            else:
                stale += 1
                if stale >= params["patience"]:
                    break
        results.append(dict(params=params, validation=cand[1], best_epoch=cand[2]))
        if best is None or selection_key(cand[1]) > selection_key(best[1][1]):
            best = (params, cand)
    params, (state, m, epoch, scores) = best
    torch.save(dict(state_dict=state, hidden=params["hidden"], dropout=params["dropout"],
                    mean=mean.astype(np.float32), std=std.astype(np.float32), features="motion_features_v1"), MLP_PATH)
    return dict(params=params, best_epoch=epoch, validation=m, candidates=results, validation_scores=scores.tolist())


_MLP = None


def mlp_score(clip: np.ndarray) -> float:
    global _MLP
    import torch
    if _MLP is None:
        saved = torch.load(MLP_PATH, map_location="cpu", weights_only=False)
        model = build_mlp(saved["hidden"], saved["dropout"])
        model.load_state_dict(saved["state_dict"])
        _MLP = (model.eval(), saved["mean"], saved["std"])
    model, mean, std = _MLP
    x = torch.tensor((motion_features(clip).reshape(1, -1) - mean) / std, dtype=torch.float32)
    with torch.no_grad():
        return float(torch.sigmoid(model(x)).reshape(-1)[0])

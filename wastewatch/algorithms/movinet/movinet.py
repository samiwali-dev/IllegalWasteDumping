"""MoViNet A0 (unofficial PyTorch implementation, Atze00/MoViNet-pytorch @ c2d1edf).

Two models share the architecture:
* clip model   - 24 frames over the whole video (112 px): "is there dumping in this video?"
* window model - 24 frames at 8 fps = 3 s (172 px), slid over the video: "when?"
"""
from __future__ import annotations

from pathlib import Path

import threading

import numpy as np

from wastewatch import config
from algorithms.common import clips as C

HERE = Path(__file__).resolve().parent
CLIP_PATH = HERE / "movinet_clip.pt"
WINDOW_PATH = HERE / "movinet_window.pt"
KINETICS_URL = ("https://raw.githubusercontent.com/Atze00/MoViNet-pytorch/"
                "c2d1edf48fc6c5259707f9d833f22171b4f63493/weights/modelA0_statedict_v3")
KINETICS_SHA256 = "7fa4d3b5a1c3970d581476782f8892c24d46c10433b7bd8ea4fc4ccdc36224e1"
KINETICS_PATH = HERE / "movinet_a0_kinetics600.pt"


def build(tf_like: bool = True):
    from movinets import MoViNet
    from movinets.config import _C
    from torch import nn

    class ActionMoViNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.network = MoViNet(_C.MODEL.MoViNetA0, causal=False, pretrained=False, num_classes=1,
                                   conv_type="3d", tf_like=tf_like)

        def forward(self, clips):  # [B, T, C, H, W] -> logits [B]
            return self.network(clips.permute(0, 2, 1, 3, 4).contiguous()).squeeze(-1)

    return ActionMoViNet()


def kinetics_weights() -> str:
    """Path to the Kinetics-600 pretrained backbone (downloaded once, checksum-verified)."""
    import hashlib
    import urllib.request
    if not KINETICS_PATH.is_file():
        KINETICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(KINETICS_URL, timeout=120) as r:
            KINETICS_PATH.write_bytes(r.read())
    if hashlib.sha256(KINETICS_PATH.read_bytes()).hexdigest() != KINETICS_SHA256:
        raise ValueError("Kinetics checkpoint checksum mismatch")
    return str(KINETICS_PATH)


def to_tensor(batch: np.ndarray, device):
    import torch
    return torch.from_numpy(np.ascontiguousarray(batch)).permute(0, 1, 4, 2, 3).float().div_(255).to(device)


_LOADED: dict = {}
_LOCK = threading.Lock()


def load(path, device=None):
    import torch
    device = device or config.device()
    key = (str(path), device)
    with _LOCK:
        if key not in _LOADED:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            model = build(tf_like=bool(saved.get("tf_like", True)))
            model.load_state_dict(saved["state_dict"])
            _LOADED[key] = model.to(device).eval()
        return _LOADED[key]


def clip_score(clip: np.ndarray, device=None) -> float:
    import torch
    device = device or config.device()
    with torch.inference_mode():
        return float(torch.sigmoid(load(CLIP_PATH, device)(to_tensor(clip[None], device)))[0])


def scan_windows(frames, times, device=None, stride: int = 4, batch: int = 16, model=None):
    """Score every 3 s window. Returns (centre_times [K], scores [K])."""
    import torch
    device = device or config.device()
    model = model or load(WINDOW_PATH, device)
    starts = C.window_starts(len(frames), stride)
    scores = []
    with torch.inference_mode():
        for i in range(0, len(starts), batch):
            x = to_tensor(np.stack([C.window_clip(frames, s) for s in starts[i:i + batch]]), device)
            scores += torch.sigmoid(model(x)).reshape(-1).float().cpu().tolist()
    centres = [float(times[min(len(times) - 1, s + C.WINDOW_FRAMES // 2)]) for s in starts]
    return np.asarray(centres), np.asarray(scores)


def video_score(window_scores, top_k: int = 2) -> float:
    """Mean of the top-k window scores (robust to one noisy window)."""
    top = np.sort(np.asarray(window_scores))[::-1][:top_k]
    return float(top.mean()) if len(top) else 0.0

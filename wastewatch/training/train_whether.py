"""Train the four "is there dumping?" models on fit videos; select on validation videos.

  python wastewatch/training/train_whether.py classic   # Optical Flow + SVM, MLP
  python wastewatch/training/train_whether.py clip      # MoViNet clip model (Kinetics-600 transfer)
  python wastewatch/training/train_whether.py window    # MoViNet window model (init: v4 clip model)
  python wastewatch/training/train_whether.py fusion    # choose how to combine scores

Official test videos are never loaded (protocol.fit_videos / validation_videos only).
Reports: wastewatch/reports/<name>.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from wastewatch import config, protocol
from algorithms.common.features import flow_features, motion_features
from algorithms.svm import svm as SVM
from algorithms.mlp import mlp as MLP
from algorithms.common.metrics import save_report
from algorithms.common import clips as C
from algorithms.movinet import movinet as M
from algorithms.common.metrics import binary_metrics, selection_key
from algorithms.hybrid import hybrid as events


def _clips(videos):
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(6) as pool:
        return np.stack(list(pool.map(C.cached_clip, videos)))


def _labels(videos):
    return np.array([v.label for v in videos])


# ------------------------------------------------------------------ classic

def train_classic():
    fit, val = protocol.fit_videos(), protocol.validation_videos()
    t0 = time.time()
    xf, xv = _clips(fit), _clips(val)
    print(f"clips {xf.shape} {xv.shape} in {time.time() - t0:.0f}s", flush=True)
    with ThreadPoolExecutor(8) as pool:
        ff = np.stack(list(pool.map(flow_features, xf)))
        fv = np.stack(list(pool.map(flow_features, xv)))
        mf = np.stack(list(pool.map(motion_features, xf)))
        mv = np.stack(list(pool.map(motion_features, xv)))
    svm = SVM.train_svm(ff, _labels(fit), fv, _labels(val))
    mlp = MLP.train_mlp(mf, _labels(fit), mv, _labels(val))
    for name, rep in (("svm", svm), ("mlp", mlp)):
        rep.update(protocol="fit 320 / validation 80; official test unused",
                   validation_ids=[v.video_id for v in val])
        save_report(name, rep)
        print(name, rep["params"], rep["validation"], flush=True)


# ------------------------------------------------------------------ MoViNet clip model

def train_clip(epochs=12, patience=4, batch=4):
    import torch
    from torch import nn
    device = config.device()
    random.seed(config.SEED); np.random.seed(config.SEED); torch.manual_seed(config.SEED)
    fit, val = protocol.fit_videos(), protocol.validation_videos()
    xf, xv, yf, yv = _clips(fit), _clips(val), _labels(fit), _labels(val)
    model = M.build(tf_like=True)
    state = torch.load(M.kinetics_weights(), map_location="cpu", weights_only=True)
    target = model.network.state_dict()
    compatible = {k: v for k, v in state.items() if k in target and v.shape == target[k].shape}
    missing, extra = model.network.load_state_dict(compatible, strict=False)
    if extra or any(not k.startswith("classifier.3.") for k in missing):
        raise ValueError(f"Unexpected pretrained keys: {missing} {extra}")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    report = dict(protocol="fit 320 / validation 80; official test unused", init="Kinetics-600 (sha256 checked)",
                  hyper=dict(epochs=epochs, patience=patience, batch=batch, lr=2e-4, head_warmup_epochs=2,
                             batchnorm="frozen pretrained statistics", augment=["hflip", "brightness 0.9-1.1"]),
                  history=[])
    best, stale = None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for name, p in model.named_parameters():
            p.requires_grad_(epoch > 2 or ".classifier." in name)
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm3d):
                layer.eval()
        order = np.random.default_rng(config.SEED + epoch).permutation(len(xf))
        total = 0.0
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            x = M.to_tensor(xf[idx], device)
            if random.random() < 0.5:
                x = x.flip(-1)
            x = (x * random.uniform(0.9, 1.1)).clamp(0, 1)
            y = torch.tensor(yf[idx], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.inference_mode():
            scores = np.concatenate([torch.sigmoid(model(M.to_tensor(xv[s:s + 8], device))).cpu().numpy()
                                     for s in range(0, len(xv), 8)])
        m = binary_metrics(yv, scores)
        report["history"].append(dict(epoch=epoch, train_loss=total / len(xf), validation=m))
        print(json.dumps(report["history"][-1]), flush=True)
        if best is None or selection_key(m) > selection_key(best[1]):
            best, stale = (epoch, m, scores), 0
            torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()}, tf_like=True,
                            selected_epoch=epoch, validation=m), M.CLIP_PATH)
        else:
            stale += 1
            if stale >= patience:
                break
    report.update(best_epoch=best[0], validation=best[1], validation_scores=best[2].tolist(),
                  validation_ids=[v.video_id for v in val])
    save_report("movinet_clip", report)


# ------------------------------------------------------------------ MoViNet window model

def _event_index(video, times):
    if not video.label or video.event_time is None or not 0 <= video.event_time <= times[-1]:
        return None
    return int(np.argmin(np.abs(times - video.event_time)))


def _sample_windows(fit, rng):
    """(video index, start, label, weight): 6 jittered positives per event, 3 random windows per
    normal video, 1 far (> 5 s) negative per dumping video at half weight."""
    out = []
    for i, (video, frames, times) in enumerate(fit):
        last = max(0, len(frames) - C.WINDOW_FRAMES)
        e = _event_index(video, times)
        if video.label and e is not None:
            for _ in range(6):
                out.append((i, int(np.clip(e + rng.integers(-6, 7) - C.WINDOW_FRAMES // 2, 0, last)), 1, 1.0))
            far = [s for s in range(0, last + 1, 4) if abs(s + C.WINDOW_FRAMES // 2 - e) > 5 * C.WINDOW_FPS]
            if far:
                out.append((i, int(rng.choice(far)), 0, 0.5))
        elif not video.label:
            for _ in range(3):
                out.append((i, int(rng.integers(0, last + 1)), 0, 1.0))
    return out


def _augment(clip, rng):
    x = clip
    if rng.random() < 0.5:
        x = x[:, :, ::-1]
    if rng.random() < 0.5:
        size = x.shape[1]
        crop = int(size * rng.uniform(0.8, 1.0))
        oy, ox = rng.integers(0, size - crop + 1), rng.integers(0, size - crop + 1)
        x = np.stack([cv2.resize(np.ascontiguousarray(f[oy:oy + crop, ox:ox + crop]), (size, size)) for f in x])
    return np.clip(x.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12), 0, 255)


def _window_eval(model, validation, device):
    labels, scores, errs = [], [], []
    for video, frames, times in validation:
        centres, s = M.scan_windows(frames, times, device, model=model)
        labels.append(video.label)
        scores.append(M.video_score(s))
        if video.label and video.event_time is not None:
            errs.append(abs(centres[int(np.argmax(s))] - video.event_time))
    m = binary_metrics(labels, scores)
    m.update(peak_median_error_s=round(float(np.median(errs)), 2), peak_within_2s=round(float(np.mean(np.array(errs) <= 2)), 3))
    return m, np.asarray(scores)


def train_window(epochs=10, batch=8, lr=1e-4):
    import torch
    from torch import nn
    device = config.device()
    random.seed(config.SEED); np.random.seed(config.SEED); torch.manual_seed(config.SEED)
    with ThreadPoolExecutor(6) as pool:
        fit = list(pool.map(lambda v: (v, *C.cached_windows(v)), protocol.fit_videos()))
        validation = list(pool.map(lambda v: (v, *C.cached_windows(v)), protocol.validation_videos()))
    model = M.build(tf_like=True)
    init = M.CLIP_PATH
    model.load_state_dict(torch.load(init, map_location="cpu", weights_only=True)["state_dict"])
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    rng = np.random.default_rng(config.SEED)
    report = dict(protocol="fit windows / validation full-video scan; official test unused",
                  init=init.name, window=dict(fps=C.WINDOW_FPS, frames=C.WINDOW_FRAMES, size=C.WINDOW_SIZE),
                  hyper=dict(epochs=epochs, batch=batch, lr=lr), history=[])
    best = None
    for epoch in range(1, epochs + 1):
        samples = _sample_windows(fit, rng)
        rng.shuffle(samples)
        model.train()
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm3d):
                layer.eval()
        for name, p in model.named_parameters():
            p.requires_grad_(epoch > 1 or ".classifier." in name)
        total, t0 = 0.0, time.time()
        for i in range(0, len(samples), batch):
            chunk = samples[i:i + batch]
            x = torch.from_numpy(np.stack([_augment(C.window_clip(fit[v][1], s), rng) for v, s, _, _ in chunk]))
            x = x.permute(0, 1, 4, 2, 3).div_(255).to(device)
            y = torch.tensor([c[2] for c in chunk], dtype=torch.float32, device=device)
            w = torch.tensor([c[3] for c in chunk], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            loss = (loss_fn(model(x).reshape(-1), y) * w).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(chunk)
        model.eval()
        m, scores = _window_eval(model, validation, device)
        report["history"].append(dict(epoch=epoch, train_loss=total / len(samples), seconds=round(time.time() - t0), validation=m))
        print(json.dumps(report["history"][-1]), flush=True)
        if best is None or selection_key(m) > selection_key(best[1]):
            best = (epoch, m, scores)
            torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()}, tf_like=True,
                            window=report["window"], selected_epoch=epoch, validation=m), M.WINDOW_PATH)
    report.update(best_epoch=best[0], validation=best[1], validation_scores=best[2].tolist(),
                  validation_ids=[v.video_id for v in protocol.validation_videos()])
    save_report("movinet_window", report)


# ------------------------------------------------------------------ fusion

def choose_fusion():
    val = protocol.validation_videos()
    ids = [v.video_id for v in val]
    y = _labels(val)
    scores = {}
    for name in ("svm", "mlp", "movinet_clip", "movinet_window"):
        rep = json.loads((config.REPORTS / f"{name}.json").read_text(encoding="utf-8"))
        if rep["validation_ids"] != ids:
            raise ValueError(f"{name}: validation order differs")
        scores[name] = np.asarray(rep["validation_scores"])
    options = [{"movinet_window": 1}, {"movinet_clip": 1}, {"movinet_window": 1, "movinet_clip": 1},
               {"movinet_window": 2, "movinet_clip": 1}, {"movinet_window": 1, "movinet_clip": 2},
               {"movinet_window": 1, "movinet_clip": 1, "mlp": 1},
               {"movinet_window": 1, "movinet_clip": 1, "mlp": 1, "svm": 1}]
    candidates = []
    for weights in options:
        total = sum(weights.values())
        p = sum(w * scores[k] for k, w in weights.items()) / total
        for threshold in (0.3, 0.4, 0.5, 0.6, 0.7):
            candidates.append(dict(weights=weights, threshold=threshold, validation=binary_metrics(y, p, threshold)))
    candidates.sort(key=lambda c: selection_key(c["validation"]), reverse=True)
    best = dict(candidates[0], selected_on="validation 80 (official train); test unused")
    events.FUSION_PATH.write_text(json.dumps(best, indent=1) + "\n", encoding="utf-8")
    save_report("fusion", dict(best=best, candidates=candidates[:15]))
    print(best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["classic", "clip", "window", "fusion"])
    step = ap.parse_args().step
    dict(classic=train_classic, clip=train_clip, window=train_window, fusion=choose_fusion)[step]()

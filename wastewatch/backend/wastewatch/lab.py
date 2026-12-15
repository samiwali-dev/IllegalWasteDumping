"""AI Laboratory: show what each classical model actually sees for one validation video.

* the 24 sampled frames (contact strip),
* an optical-flow picture between two consecutive sampled frames (hue = direction, brightness = speed),
* the 4x4 mean-motion grid for each of the 4 time bins (exactly the SVM's feature layout),
* every model's real score for this video,
* a 2-D PCA projection of the 80 validation videos' SVM features with this video placed on it.
  The shaded boundary comes from an SVM trained on the 2-D points only - an illustration of the idea
  of a decision boundary, not the 320-D production model (that is stated in the response).
"""
from __future__ import annotations

import base64
import json

import cv2
import numpy as np

from wastewatch import config, protocol
from algorithms.common.features import FLOW_LIMIT, flow_features
from algorithms.svm import svm as SVM
from algorithms.mlp import mlp as MLP
from algorithms.common.metrics import save_report
from algorithms.common import clips as C
from algorithms.movinet import movinet as M

PROJECTION = config.REPORTS / "lab_projection.json"


def _uri(img_bgr, quality=82) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]).decode()


def _flow_picture(a_rgb, b_rgb):
    a, b = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a_rgb, b_rgb))
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 2, 15, 3, 5, 1.2, 0)
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*a.shape, 3), np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / 4.0 * 255, 0, 255).astype(np.uint8)
    return cv2.resize(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), (224, 224), interpolation=cv2.INTER_NEAREST)


def _projection():
    if PROJECTION.is_file():
        return json.loads(PROJECTION.read_text(encoding="utf-8"))
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    vids = protocol.validation_videos()
    X = np.stack([flow_features(C.cached_clip(v)) for v in vids])
    y = np.array([v.label for v in vids])
    scaler = StandardScaler().fit(X)
    pca = PCA(2, random_state=config.SEED).fit(scaler.transform(X))
    P = pca.transform(scaler.transform(X))
    svm2 = SVC(kernel="rbf", C=1.0, gamma="scale").fit(P, y)
    lo, hi = P.min(0) - 0.5, P.max(0) + 0.5
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 40), np.linspace(lo[1], hi[1], 40))
    grid = svm2.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(40, 40)
    data = dict(points=[dict(video_id=v.video_id, x=round(float(p[0]), 3), y=round(float(p[1]), 3), label=int(l))
                        for v, p, l in zip(vids, P, y)],
                grid=dict(x=[round(float(v), 3) for v in gx[0]], y=[round(float(v), 3) for v in gy[:, 0]],
                          decision=[[round(float(v), 3) for v in row] for row in grid]),
                explained_variance=[round(float(v), 3) for v in pca.explained_variance_ratio_],
                mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), components=pca.components_.tolist(),
                note="2-D illustration: PCA of the 320 SVM features of the 80 validation videos; the boundary is an SVM "
                     "trained on these 2-D points, not the production model.")
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    PROJECTION.write_text(json.dumps(data) + "\n", encoding="utf-8")
    return data


def features_view(video: protocol.Video) -> dict:
    clip = C.cached_clip(video)
    feats = flow_features(clip)
    per_bin = feats.reshape(4, 4, 4, 5)[..., 2]           # [time bin, row, col] mean |v| in px/frame
    strip = np.concatenate([cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in clip[::4]], axis=1)
    mid = len(clip) // 2
    proj = _projection()
    z = (feats - np.array(proj["mean"])) / np.array(proj["scale"])
    xy = np.array(proj["components"]) @ z
    scores = dict(svm=SVM.svm_score(clip), mlp=MLP.mlp_score(clip), movinet_clip=M.clip_score(clip))
    return dict(video_id=video.video_id, label=video.label, event_time=video.event_time,
                frames_strip=_uri(strip), flow_picture=_uri(_flow_picture(clip[mid - 1], clip[mid])),
                flow_pair=[mid - 1, mid], motion_grid=[[[round(float(v), 3) for v in row] for row in b] for b in per_bin],
                motion_unit="mean optical-flow magnitude (pixels per sampled frame at 112 px, clipped at %g)" % FLOW_LIMIT,
                scores={k: round(float(v), 4) for k, v in scores.items()},
                feature_dims=dict(svm=int(feats.size), mlp=528),
                projection=dict(proj_points=proj["points"], grid=proj["grid"], explained_variance=proj["explained_variance"],
                                this=dict(x=round(float(xy[0]), 3), y=round(float(xy[1]), 3)), note=proj["note"]))

"""Live monitoring: one stateful session per camera, fed continuously (never restarted per frame).

Inputs
* browser / phone camera: JPEG frames over a WebSocket (api/app.py /api/live)
* server-side streams: an authorised RTSP/HTTP camera or a recorded video replayed at real-time
  speed (StreamMonitor) - the same session logic, so simulation tests exactly what a camera would.

State kept per session (bounded):
* rolling 3 s window of 172 px letterboxed RGB frames at 8 fps for the window model,
* rolling ~15 s of 640 px frames for the release locator and evidence.
Every 4 new frames (0.5 s) the newest window is scored. `consecutive_windows` windows at or above
the alert threshold raise an alert (temporal consistency); the locator then runs on the buffer in a
worker thread, an incident with privacy-masked evidence is stored, and the result is pushed back.
Backpressure: frames arriving faster than 8 fps are dropped (counted); while the model is busy
the newest frame replaces the waiting one instead of queueing without limit.
"""
from __future__ import annotations

import threading
import time
from collections import deque

import cv2
import numpy as np

from wastewatch import config
from algorithms.common import clips as C
from algorithms.movinet import movinet as M

LOCATOR_WIDTH = 640
BUFFER_S = 15.0


class LiveSession:
    def __init__(self, settings: dict | None = None, source: dict | None = None, store_incidents: bool = True):
        from wastewatch import settings_store
        cfg = settings or settings_store.all_settings()
        self.threshold = cfg["live.alert_threshold"]
        self.recent_scores: list[float] = []
        self.alert_score = None
        self.need_hits = cfg["live.consecutive_windows"]
        self.cooldown = cfg["live.cooldown_seconds"]
        self.cfg = cfg
        self.source = source
        self.store_incidents = store_incidents
        self.window = deque(maxlen=C.WINDOW_FRAMES)
        self.work = deque()            # (t, frame_640, scale)
        self.last_t = None
        self.new_frames = 0
        self.hits = 0
        self.cooldown_until = 0.0
        self.locating = False
        self.outbox: deque = deque()
        self.frame_size = None
        self.lock = threading.Lock()
        self.stats = dict(received=0, processed=0, dropped=0, scored=0, alerts=0, last_latency_ms=None,
                          started=time.time(), recent=deque(maxlen=40), recent_in=deque(maxlen=80))

    # ------------------------------------------------------------------ input
    def add_jpeg(self, jpeg: bytes, t: float) -> list[dict]:
        self.stats["received"] += 1
        self.stats["recent_in"].append(time.time())
        if self.last_t is not None and t - self.last_t < 1.0 / C.WINDOW_FPS - 0.01:
            self.stats["dropped"] += 1
            return self._drain()       # keep ~8 fps
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return [dict(type="error", message="Unreadable frame")]
        return self._process(frame, t)

    add_frame = add_jpeg               # backwards compatible name

    def add_bgr(self, frame: np.ndarray, t: float) -> list[dict]:
        self.stats["received"] += 1
        self.stats["recent_in"].append(time.time())
        if self.last_t is not None and t - self.last_t < 1.0 / C.WINDOW_FPS - 0.01:
            self.stats["dropped"] += 1
            return self._drain()
        return self._process(frame, t)

    def _process(self, frame, t) -> list[dict]:
        self.last_t = t
        self.stats["processed"] += 1
        size = (frame.shape[1], frame.shape[0])
        if self.frame_size is not None and size != self.frame_size:   # resolution changed (e.g. phone rotated):
            self.work.clear()                                           # old frames cannot be stacked with new ones
            self.window.clear()
        self.frame_size = size
        self.window.append(C.letterbox_rgb(frame, C.WINDOW_SIZE))
        scale = min(1.0, LOCATOR_WIDTH / frame.shape[1])
        small = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else frame.copy()
        self.work.append((t, small, scale))
        while self.work and t - self.work[0][0] > BUFFER_S:
            self.work.popleft()
        self.new_frames += 1
        out = self._drain()
        if len(self.window) == C.WINDOW_FRAMES and self.new_frames >= 4:
            self.new_frames = 0
            out.append(self._score(t))
        return out

    # ------------------------------------------------------------------ model
    def _score(self, t: float) -> dict:
        import torch
        t0 = time.perf_counter()
        clip = np.stack(self.window)[None]
        with torch.inference_mode():
            score = float(torch.sigmoid(M.load(M.WINDOW_PATH)(M.to_tensor(clip, config.device())))[0])
        latency = (time.perf_counter() - t0) * 1000
        self.stats["scored"] += 1
        self.stats["last_latency_ms"] = round(latency, 1)
        self.stats["recent"].append(time.time())
        self.hits = self.hits + 1 if score >= self.threshold else 0
        self.recent_scores = (self.recent_scores + [score])[-max(1, self.need_hits):]
        alert = self.hits >= self.need_hits and t >= self.cooldown_until and not self.locating
        if alert:
            self.cooldown_until = t + self.cooldown
            self.hits = 0
            self.locating = True
            self.stats["alerts"] += 1
            self.alert_score = max(self.recent_scores) if self.recent_scores else score
            threading.Thread(target=self._locate, args=(t, list(self.work)), daemon=True).start()
        return dict(type="score", t=round(t, 2), score=round(score, 4), alert=alert, latency_ms=round(latency, 1),
                    threshold=self.threshold)

    def metrics(self) -> dict:
        now = time.time()
        # list(deque) is one atomic copy; iterating the deque itself while the monitor thread appends can raise
        rec = [x for x in list(self.stats["recent"]) if now - x < 5]
        rin = [x for x in list(self.stats["recent_in"]) if now - x < 5]
        return dict(type="metrics", received=self.stats["received"], processed=self.stats["processed"],
                    dropped=self.stats["dropped"], scored=self.stats["scored"], alerts=self.stats["alerts"],
                    input_fps=round(len(rin) / 5, 1), processed_fps=round(len(rec) * 4 / 5, 1),
                    windows_per_s=round(len(rec) / 5, 2), latency_ms=self.stats["last_latency_ms"],
                    buffer_s=round(self.work[-1][0] - self.work[0][0], 1) if len(self.work) > 1 else 0.0,
                    locating=self.locating, model="movinet_window", device=config.device())

    # ------------------------------------------------------------------ alert -> locate -> incident
    def _locate(self, t_alert: float, work):
        from algorithms.locator import locator
        from algorithms.waste_detector import waste
        from wastewatch.engine.analysis import interpret
        from wastewatch.waste.catalog import unidentified
        try:
            frames = [f for _, f, _ in work]
            times = np.asarray([x for x, _, _ in work])
            scale = work[0][2]
            found = locator.locate(scene=locator.scene_from_frames(frames, times, scale), peak_time=t_alert - 1.5)
            best = found["best"]
            msg = dict(type="alert", t=round(t_alert, 2), frame_size=self.frame_size, box=None, what=None,
                       window_score=round(self.alert_score, 4) if self.alert_score is not None else None,
                       interpretation=interpret(best))
            if best:
                k = int(np.argmin(np.abs(times - best["evidence_time"])))
                named = best["item"]
                if named is None:
                    big = cv2.resize(frames[k], None, fx=1 / scale, fy=1 / scale)
                    named = waste.name_region(big, best["box"])
                if named and (named.get("confidence") or 0) < self.cfg["waste.min_confidence"]:
                    named = None
                msg.update(box=best["box"], release_time=best["release_time"], evidence_time=best["evidence_time"], score=best["score"],
                           owner=best.get("owner"), kind=best.get("kind") if best.get("drop") else None,
                           what={k2: v for k2, v in named.items() if k2 != "bbox_xyxy"} if named else dict(unidentified(), confidence=None))
            if self.store_incidents:
                msg["incident_id"] = self._store(msg, best, frames, times, scale)
            self.outbox.append(msg)
        except Exception as exc:
            self.outbox.append(dict(type="error", message=f"locator: {exc}"))
        finally:
            self.locating = False

    def _store(self, msg, best, frames, times, scale) -> str | None:
        from wastewatch import incidents
        from wastewatch.engine import evidence
        iid = incidents.new_id()
        try:
            manifest = evidence.build_from_frames(iid, frames, times, scale, best, focus_time=msg["t"],
                                                  mask_faces=self.cfg["privacy.mask_faces"])
        except Exception as exc:
            manifest = dict(files={}, error=str(exc))
        interp = msg["interpretation"]
        status = "pending" if interp == "left_behind" else "uncertain"
        start = min(msg["t"] - 3, msg.get("release_time", msg["t"]) - 1)   # the span always contains the release
        inc = incidents.create(incident_id=iid, analysis_id=None, source=self.source, origin="live", video_time=msg["t"],
                               start_time=round(max(0.0, start), 2), end_time=msg["t"], interpretation=interp,
                               confidence=msg.get("window_score", self.threshold), action_score=msg.get("window_score"), item=msg.get("what"), box=msg.get("box"),
                               frame_size=list(self.frame_size or []), status=status, mode="live", evidence=manifest,
                               details=dict(verdict=status, trajectory=(best or {}).get("trajectory"),
                                            kind=msg.get("kind"), owner=msg.get("owner"),
                                            item_source=(msg.get("what") or {}).get("source"),
                                            note="Live alert: window model above threshold for consecutive windows"))
        return inc["id"]

    def _drain(self) -> list[dict]:
        out = []
        while self.outbox:
            out.append(self.outbox.popleft())
        return out


class StreamMonitor:
    """Server-side source: a camera URL (authorised hosts only) or a local video replayed in real time."""

    def __init__(self, target: str, session: LiveSession, realtime: bool = True, preview_fps: float = 5.0):
        self.target, self.session, self.realtime = target, session, realtime
        self.preview_fps = preview_fps
        self.messages: deque = deque(maxlen=200)    # (sequence number, message); readers keep the last seq seen
        self.seq = 0
        self.preview: bytes | None = None
        self.state = "starting"
        self.error = None
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self._stop.set()

    def flush(self, timeout: float = 90.0):
        """After the last frame: wait for a locate step still running, then publish its alert, so an
        event near the end of a recording is not lost when the source stops."""
        end = time.time() + timeout
        while self.session.locating and time.time() < end and not self._stop.is_set():
            time.sleep(0.2)
        for m in self.session._drain():
            self.publish(m)

    def publish(self, message: dict):
        self.seq += 1
        self.messages.append((self.seq, message))

    def since(self, seq: int) -> tuple[int, list[dict]]:
        items = list(self.messages)
        return (items[-1][0] if items else seq), [m for i, m in items if i > seq]

    def _open(self):
        cap = cv2.VideoCapture(self.target)
        return cap if cap.isOpened() else None

    def _run(self):
        try:
            self._run_loop()
        finally:   # free the frame buffers (~15 s of frames) once the stream is over; metrics and messages stay
            if self.state in ("finished", "failed", "stopped"):
                self.session.work.clear()
                self.session.window.clear()

    def _run_loop(self):
        retries, last_preview = 0, 0.0
        base = 0.0      # time keeps increasing across reconnects, so frames after a reconnect are not dropped
        while not self._stop.is_set():
            cap = self._open()
            if cap is None:
                retries += 1
                self.state, self.error = "reconnecting", "Cannot open the stream"
                if retries > 5:
                    self.state = "failed"
                    return
                time.sleep(min(10, 2 ** retries))
                continue
            retries, self.state, self.error = 0, "running", None
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            if not 1.0 <= fps <= 240.0:      # some cameras report nonsense (0, 90000)
                fps = 25.0
            t0, n, t = time.time(), 0, base
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                n += 1
                t = base + (n / fps if self.realtime else time.time() - t0)
                if self.realtime:          # files: play at real speed so timing matches a live camera
                    delay = t0 + (t - base) - time.time()
                    if delay > 0:
                        time.sleep(delay)
                for m in self.session.add_bgr(frame, t):
                    self.publish(m)
                if time.time() - last_preview >= 1 / self.preview_fps:
                    last_preview = time.time()
                    small = cv2.resize(frame, (640, round(frame.shape[0] * 640 / frame.shape[1])))
                    self.preview = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
            cap.release()
            base = t + 1.0 / fps
            if self.realtime and not self.target.lower().startswith(("rtsp://", "http://", "https://")):
                self.flush()
                self.state = "finished"     # recorded video ended
                return
            self.state = "reconnecting"
        self.state = "stopped"

"""Regression tests for problems found by the December 2026 review (engine, live, evidence)."""
import numpy as np
import pytest

from algorithms.locator import locator as L
from algorithms.locator import tracks as T
from algorithms.people_detector.actors import ActorFrame


def _scene(actor_frames, tracks, n):
    frames = [np.full((360, 640, 3), 90, np.uint8) for _ in range(n)]
    return L.Scene(frames, np.arange(n) / 10.0, 1.0, actor_frames, tracks, 640, 360)


def _walker(n, leave_at=15):
    out = []
    for k in range(n):
        x = 100 if k < leave_at else 100 + 12 * (k - leave_at)
        out.append(ActorFrame(np.array([[x, 100, x + 40, 260]], np.float32), np.array([0]), np.array([0])))
    return out


def _drop_track(tid, k0, n, box=(120, 240, 135, 258)):
    return T.Track(tid, [T.Observation(k, k / 10.0, list(box), "blob", change=60) for k in range(k0, n)])


def test_drop_needs_two_seconds_alone():
    n = 40
    long_tr, short_tr = _drop_track(0, 16, n), _drop_track(1, 16, 30)     # seen until 3.9 s vs 2.9 s
    sc = _scene(_walker(n), [long_tr, short_tr], n)
    f_long, f_short = L.track_features(sc, long_tr, None), L.track_features(sc, short_tr, None)
    assert L.is_drop(f_long, sc, long_tr)
    rel, _, _ = L.release_and_evidence(sc, short_tr)
    assert short_tr.last.t - rel < L.MIN_ALONE_S and not L.is_drop(f_short, sc, short_tr)


def test_actor_silhouette_is_not_a_drop():
    n = 40
    actors = _walker(n)
    for k in range(20, 26):                       # the detector misses the person for a moment...
        actors[k] = ActorFrame()
    ghost = T.Track(0, [T.Observation(k, k / 10.0, [158 + 12 * (k - 20), 100, 198 + 12 * (k - 20), 260], "blob")
                        for k in range(20, 26)])  # ...and their own shape shows up as a "new region"
    sc = _scene(actors, [ghost], n)
    assert L.is_ghost(sc, ghost)            # measured but not part of is_drop (see its docstring)


def test_one_object_split_in_two_counts_once():
    n = 40
    a, b = _drop_track(0, 16, n, (120, 240, 128, 258)), _drop_track(1, 17, n, (129, 240, 137, 258))
    far = _drop_track(2, 30, n, (300, 240, 315, 258))
    sc = _scene(_walker(n), [a, b, far], n)
    own = L.owner(sc, a)
    assert L.distinct_drops(sc, [(a, own), (b, own)]) == {own["id"]: 1}
    assert L.drop_kind(sc, a, own, None, 1) == "littering"
    assert L.distinct_drops(sc, [(a, own), (far, own)])[own["id"]] == 2


def test_opening_second_objects_are_not_drops():
    f = dict(near_birth=1, actor_left=1, static=1, persist=1, inside_actor=0, late_birth=0)
    assert not L.is_drop(f)


def test_camera_shake_is_detected():
    rng = np.random.default_rng(0)
    base = (rng.random((360, 680)) * 255).astype(np.uint8)
    still = [np.dstack([base[:, :640]] * 3) for _ in range(3)]
    shifted = [np.dstack([base[:, 20:660]] * 3)]  # 20 px pan at 640 px = 5 px at 160 px
    moved = L.camera_moved(still + shifted)
    assert not moved[:3].any() and moved[3]


def test_merge_never_loses_a_candidate():
    from wastewatch.engine.analysis import merge_same_object
    loc = dict(release_time=5.0, box=[10, 10, 50, 50])
    cand = dict(start=3, end=7, peak_time=5, probability=0.75, verdict="littering_candidate", located=loc)
    unclear = dict(start=4, end=8, peak_time=6, probability=0.80, verdict="uncertain", located=dict(loc, release_time=5.5))
    out = merge_same_object([cand, unclear])
    assert len(out) == 1 and out[0]["verdict"] == "littering_candidate" and out[0]["end"] == 8


def test_evidence_fails_closed_when_people_cannot_be_found(monkeypatch, tmp_path):
    from wastewatch import config
    from algorithms.people_detector import actors
    from wastewatch.engine import evidence
    monkeypatch.setattr(config, "INCIDENTS", tmp_path)
    monkeypatch.setattr(actors, "track", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no weights")))
    frames = [np.full((90, 160, 3), 120, np.uint8) for _ in range(8)]
    m = evidence.build_from_frames("INC-20260101-ABCDEF", frames, np.arange(8) / 8, 1.0, None, 0.5, mask_faces=True)
    assert m["files"] == {} and m["privacy_masking"] is False and "not stored" in m["error"]
    assert not any(p.suffix in (".jpg", ".webm", ".mp4") for p in (tmp_path / "INC-20260101-ABCDEF").iterdir())


def test_stream_time_keeps_increasing_across_reconnects(monkeypatch):
    from wastewatch import live

    class Cap:                                   # 5 frames per connection, camera reports a bogus fps
        def __init__(self): self.n = 0
        def isOpened(self): return True
        def get(self, prop): return 90000.0
        def read(self):
            self.n += 1
            return (self.n <= 5), np.zeros((36, 64, 3), np.uint8)
        def release(self): pass

    class Session:
        def __init__(self): self.times, self.locating, self.work, self.window = [], False, [], []
        def add_bgr(self, frame, t):
            self.times.append(t)
            return []
        def _drain(self): return []

    sess = Session()
    mon = live.StreamMonitor("rtsp://camera.example/stream", sess, realtime=True, preview_fps=0.001)
    opened = {"n": 0}
    def fake_open():
        opened["n"] += 1
        if opened["n"] > 2:
            mon._stop.set()
            return None
        return Cap()
    monkeypatch.setattr(mon, "_open", fake_open)
    monkeypatch.setattr(live.time, "sleep", lambda s: None)
    mon._run()
    t = sess.times
    assert len(t) == 10 and all(b > a for a, b in zip(t, t[1:]))      # no restart at 0 after the reconnect
    assert abs((t[1] - t[0]) - 1 / 25) < 1e-6                         # bogus fps replaced by 25


@pytest.mark.parametrize("fps,seconds,expected", [(10, 1.5, 15), (8, 1.5, 12), (5, 1.6, 8)])
def test_frame_windows_follow_real_time(fps, seconds, expected):
    sc = L.Scene([], np.arange(40) / fps, 1.0, [], [], 640, 360)
    assert L.n_frames(sc, seconds) == expected


def test_settled_end_of_a_drifting_track_becomes_its_own_track():
    # people missed by the detector + the bags they carry: one region that drifts, then settles on the bags
    drift = [T.Observation(k, k / 10.0, [100 + 8 * k, 200, 160 + 8 * k, 260], "blob") for k in range(20)]
    settled = [T.Observation(k, k / 10.0, [260, 200, 330, 260], "blob") for k in range(20, 40)]
    tr = T.Track(0, drift + settled)
    still = T.Track(1, [T.Observation(k, k / 10.0, [10, 10, 30, 30], "blob") for k in range(40)])
    out = T.split_settled([tr, still])
    assert len(out) == 3 and out[2].first.k == 20 and out[2].last.k == 39   # the still track is not split
    short = T.Track(0, drift + settled[:5])                                   # settled for 0.4 s only
    assert len(T.split_settled([short])) == 1


def test_unknown_tracker_is_refused():
    from algorithms.people_detector import actors
    with pytest.raises(ValueError):
        actors.track([np.zeros((64, 64, 3), np.uint8)], tracker="deepsort")


def test_evidence_masking_uses_plain_detection(monkeypatch):
    """Masking must not depend on the tracker setting: a tracker can hide boxes until a track is confirmed."""
    from algorithms.people_detector import actors
    from wastewatch.engine import evidence
    seen = {}
    def fake_track(frames, **kw):
        seen.update(kw)
        return [ActorFrame() for _ in frames]
    monkeypatch.setattr(actors, "TRACKER", "bytetrack")
    monkeypatch.setattr(actors, "track", fake_track)
    evidence._persons([np.zeros((64, 64, 3), np.uint8)])
    assert seen.get("tracker") == "iou"


V4_ALGORITHMS = __import__('pathlib').Path(__file__).resolve().parents[1] / 'algorithms'


def test_weights_live_next_to_their_algorithm():
    from algorithms.people_detector import actors
    from algorithms.waste_detector import waste
    for p in (actors.MODEL_PATH, waste.WORLD_PATH, actors.BYTETRACK_CFG):
        assert p.is_file() and (V4_ALGORITHMS in p.parents)


def test_model_splits_come_from_saved_reports():
    import json
    from wastewatch import config, evaluation_store
    out = evaluation_store.splits()
    test = json.loads((config.REPORTS / "final_test.json").read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in out["rows"]}
    for name in ("svm", "mlp", "movinet_clip", "movinet_window"):
        assert rows[name]["test"]["macro_f1"] == test["models"][name]["macro_f1"]
    assert rows["decision"]["test"]["accuracy"] == test["decision"]["accuracy"]
    assert rows["hybrid"]["test"] is None                 # the stacker was not part of the one-time test
    assert all(n["id"] != "v4_test" for n in evaluation_store._not_evaluated())

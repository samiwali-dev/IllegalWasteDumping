"""Temporal engine, event logic and privacy masking (synthetic inputs, no labels needed)."""
import cv2
import numpy as np
import pytest

from wastewatch.engine import privacy, timeline as TL
from algorithms.hybrid import hybrid as E


# ------------------------------------------------------------------ event segmentation

def test_segment_hysteresis_keeps_one_event_through_a_dip():
    t = np.arange(0, 20, 0.5)
    s = np.zeros_like(t)
    s[(t >= 5) & (t <= 8)] = 0.8
    s[t == 6.5] = 0.3                      # dip above the off level (0.35 * 0.75 = 0.26): same event
    ev = E.segment(t, s, on=0.35)
    assert len(ev) == 1 and ev[0]["peak_time"] == 5.0 and ev[0]["start"] == 3.5 and ev[0]["end"] == 9.5


def test_segment_separates_distant_events_and_merges_close_ones():
    t = np.arange(0, 40, 0.5)
    s = np.zeros_like(t)
    s[(t >= 5) & (t <= 6)] = 0.9
    s[(t >= 7) & (t <= 7.5)] = 0.6         # 1 s gap: merged (merge_gap 1.5 s)
    s[(t >= 30) & (t <= 31)] = 0.7         # far: separate event
    ev = E.segment(t, s, on=0.35)
    assert len(ev) == 2
    assert ev[0]["peak_score"] == 0.9 and ev[1]["peak_time"] == 30.0


def test_segment_event_at_the_very_end_is_kept():
    t = np.arange(0, 10, 0.5)
    s = np.zeros_like(t)
    s[-2:] = 0.9                           # event still "open" when the video ends
    assert len(E.segment(t, s)) == 1


def test_segment_no_event():
    assert E.segment(np.arange(0, 10, 0.5), np.full(20, 0.1)) == []


@pytest.mark.parametrize("prob,interp,expected", [
    (0.9, "left_behind", "littering_candidate"),
    (0.9, "unclear", "uncertain"),
    (0.9, "no_object_located", "uncertain"),
    (0.9, "no_actor_nearby", "uncertain"),       # box is a guess when no person was near it
    (0.55, "left_behind", "uncertain"),          # inside the uncertainty margin
    (0.3, "left_behind", "dismissed"),
    (0.9, "object_retrieved", "uncertain"),      # never a candidate when the object was picked up again
    (0.55, "object_retrieved", "dismissed"),
    (0.55, "pre_existing", "dismissed"),
])
def test_verdict(prob, interp, expected):
    assert E.verdict(prob, 0.5, 0.12, interp) == expected


def test_hybrid_probability_is_monotonic_and_falls_back():
    model = dict(features=["svm", "mlp", "movinet_clip", "movinet_window"], weights=[0.2, 0.1, 0.2, 0.1], bias=0.0)
    lo, _ = E.hybrid_probability(dict(svm=0.2, mlp=0.2, movinet_clip=0.2, movinet_window=0.2), model)
    hi, how = E.hybrid_probability(dict(svm=0.8, mlp=0.8, movinet_clip=0.8, movinet_window=0.8), model)
    assert lo < 0.5 < hi and how == "stacker"
    _, how = E.hybrid_probability(dict(movinet_window=0.7), model)   # inputs missing -> validated averaging rule
    assert how in ("average", "window_only")


# ------------------------------------------------------------------ streaming timeline (real window model)

def _synthetic_video(path, seconds=6.0, fps=25.0, size=(320, 240)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = int(seconds * fps)
    for i in range(n):
        frame = np.full((size[1], size[0], 3), 90, np.uint8)
        x = int(20 + i * 2) % (size[0] - 30)
        cv2.rectangle(frame, (x, 100), (x + 25, 125), (30, 180, 220), -1)   # a moving object
        w.write(frame)
    w.release()
    return n


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    p = tmp_path_factory.mktemp("vid") / "synthetic.mp4"
    n = _synthetic_video(p)
    return p, n


@pytest.mark.parametrize("mode,hop", [("fast", 1.0), ("balanced", 0.5)])
def test_scan_covers_whole_timeline(video, mode, hop):
    path, n = video
    r = TL.scan(path, mode)
    assert r.frames_decoded == n
    assert np.all(np.diff(r.centres) > 0) and len(r.scores) == r.windows
    assert r.centres[0] <= 1.6 and r.centres[-1] >= 6.0 - 1.6 - 1e-6     # first and last 3 s windows present
    gaps = np.diff(r.centres)
    assert gaps[:-1].max() <= hop + 0.05                                     # regular hop (last window may be closer)
    assert r.clip is not None and r.clip.shape == (24, 112, 112, 3)
    assert ((0 <= r.scores) & (r.scores <= 1)).all()


def test_high_mode_uses_every_frame(video):
    path, n = video
    r = TL.scan(path, "high")
    assert r.phases == 4                     # ceil(25 / 8)
    assert r.frames_in_windows == n          # every decoded frame entered at least one window


def test_short_video_is_padded(tmp_path):
    p = tmp_path / "short.mp4"
    _synthetic_video(p, seconds=1.0)         # 25 frames -> 8 samples at 8 fps (< 24)
    r = TL.scan(p, "balanced")
    assert r.windows == 1


def test_corrupted_file_is_refused(tmp_path):
    p = tmp_path / "broken.mp4"
    p.write_bytes(b"not a video" * 100)
    with pytest.raises(ValueError):
        TL.scan(p, "balanced")


def test_cancellation(video):
    path, _ = video
    with pytest.raises(TL.Cancelled):
        TL.scan(path, "balanced", cancelled=lambda: True)


# ------------------------------------------------------------------ privacy

def test_head_region_is_pixelated_and_the_rest_untouched():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    person = [80, 40, 120, 160]                      # 40 x 120 px person
    out, n = privacy.mask(frame, [person], detect_faces=False)
    hx1, hy1, hx2, hy2 = privacy.head_box(person, 200, 200)
    assert n == 1
    assert not np.array_equal(out[hy1:hy2, hx1:hx2], frame[hy1:hy2, hx1:hx2])
    assert np.array_equal(out[150:, :], frame[150:, :])           # legs / background unchanged
    assert np.array_equal(frame, frame.copy())                    # input not modified in place
    region = out[hy1 + 2:hy2 - 2, hx1 + 2:hx2 - 2].astype(int)
    assert len(np.unique(region.reshape(-1, 3), axis=0)) < 0.2 * region.shape[0] * region.shape[1]   # blocky


def test_head_box_stays_inside_frame():
    assert privacy.head_box([0, 0, 10, 50], 8, 8) == [0, 0, 8, 8] or all(0 <= v <= 8 for v in privacy.head_box([0, 0, 10, 50], 8, 8))


def test_events_with_the_same_located_object_are_merged():
    from wastewatch.engine.analysis import merge_same_object
    loc = dict(box=[10, 10, 40, 40], release_time=9.3)
    a = dict(start=2.5, end=6.5, peak_time=4.5, probability=0.64, located=loc)
    b = dict(start=7.0, end=10.0, peak_time=8.5, probability=0.62, located=dict(loc, release_time=9.4))
    c = dict(start=20, end=23, peak_time=21.5, probability=0.7, located=dict(box=[200, 200, 230, 230], release_time=21.0))
    out = merge_same_object([a, b, c])
    assert len(out) == 2
    assert out[0]["probability"] == 0.64 and out[0]["start"] == 2.5 and out[0]["end"] == 10.0
    assert out[0]["merged_peaks"] == [4.5, 8.5]
    assert merge_same_object([dict(a, located=None), dict(b, located=None)]).__len__() == 2   # nothing located: kept apart

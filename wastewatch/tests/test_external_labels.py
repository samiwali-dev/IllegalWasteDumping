"""Outside test sets (ABODA): listing, browser copy, labels kept apart from MIVIA labels, and the judge."""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from wastewatch import config, external, labels


def _write_avi(path: Path, frames=45, size=(160, 120), fps=15.0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(frames):
        img = np.full((size[1], size[0], 3), 40, np.uint8)
        cv2.rectangle(img, (10 + i, 30), (40 + i, 60), (200, 200, 200), -1)
        w.write(img)
    w.release()


@pytest.fixture()
def ext(tmp_path, monkeypatch):
    root = tmp_path / "external"
    (root / "aboda").mkdir(parents=True)
    for n in (1, 2, 10):
        _write_avi(root / "aboda" / f"video{n}.avi")
    (root / "aboda" / "notes.txt").write_text("not a video")
    monkeypatch.setattr(config, "EXTERNAL", root)
    monkeypatch.setattr(config, "EXTERNAL_WEB", tmp_path / "web")
    monkeypatch.setattr(config, "LABELS_EXTERNAL", tmp_path / "labels_external")
    monkeypatch.setattr(config, "LABELS_V4", tmp_path / "labels_v4")
    external._videos.cache_clear()
    yield root
    external._videos.cache_clear()


def test_listing_is_natural_and_only_videos(ext):
    vids = external.videos("aboda")
    assert [v.video_id for v in vids] == ["video1.avi", "video2.avi", "video10.avi"]
    assert vids[0].fps == pytest.approx(15.0) and vids[0].frames == 45 and vids[0].duration == 3.0


def test_unknown_names_refused(ext):
    for bad in ("../aboda/video1.avi", "notes.txt", "video3.avi", "C:/Windows/win.ini"):
        with pytest.raises(external.UnknownVideo):
            external.require("aboda", bad)
    with pytest.raises(external.UnknownVideo):
        external.videos("nope")


def test_web_copy_keeps_frames_and_original(ext):
    v = external.require("aboda", "video1.avi")
    before = v.path.read_bytes()
    out = external.make_web_copy(v)
    cap = cv2.VideoCapture(str(out))
    n = 0
    while cap.read()[0]:
        n += 1
    assert n == v.frames and cap.get(cv2.CAP_PROP_FPS) == pytest.approx(v.fps)
    assert v.path.read_bytes() == before                      # the dataset file is never changed


def test_save_external_apart_from_mivia(ext):
    rec = labels.save_external("aboda", "video2.avi", True, 1.5, [10, 20, 60, 80], True, (160, 120),
                               action_start=1.0, action_end=2.5)
    assert rec["dataset"] == "aboda" and rec["abandoned"] and rec["box"] == [10.0, 20.0, 60.0, 80.0]
    assert (config.LABELS_EXTERNAL / "aboda" / "video2.json").is_file()
    assert not config.LABELS_V4.exists()                       # never mixed with training labels
    assert labels.all_labels() == {}
    none = labels.save_external("aboda", "video1.avi", False, None, None, False, (160, 120))
    assert none["release_time"] is None and none["box"] is None
    assert set(labels.all_external("aboda")) == {"video1.avi", "video2.avi"}


@pytest.mark.parametrize("kw", [
    dict(abandoned=True, release_time=None),                   # object left but no moment
    dict(abandoned=True, release_time=1.0, box=None),          # visible but no box
    dict(abandoned=True, release_time=2.0, action_start=2.5, action_end=2.8),  # release outside the span
])
def test_bad_external_label(ext, kw):
    args = dict(abandoned=True, release_time=1.0, box=[1, 1, 50, 50], visible=True, frame_size=(160, 120))
    args.update(kw)
    with pytest.raises(ValueError):
        labels.save_external("aboda", "video1.avi", **args)


@pytest.mark.mivia
def test_api_external_flow(ext, app_client, reviewer, viewer):
    q = "?dataset=aboda"
    assert app_client.get("/api/labels/videos" + q, headers=viewer).status_code == 403
    sets = app_client.get("/api/labels/sets", headers=reviewer).json()["sets"]
    assert {s["id"]: s["test_only"] for s in sets} == {"mivia": False, "aboda": True}
    j = app_client.get("/api/labels/videos" + q, headers=reviewer).json()
    assert j["total"] == 3 and j["videos"][0]["split"] == "test-only" and j["videos"][0]["annotated_time"] is None
    # no browser copy yet -> a clear 409, then the copy is served as WebM
    assert app_client.get("/api/labels/video/video1.avi" + q, headers=reviewer).status_code == 409
    external.make_web_copy(external.require("aboda", "video1.avi"))
    r = app_client.get("/api/labels/video/video1.avi" + q, headers=reviewer)
    assert r.status_code == 200 and r.headers["content-type"] == "video/webm"
    body = dict(release_time=1.2, visible=True, box=[5, 5, 50, 50], frame_size=[160, 120], abandoned=True)
    assert app_client.put("/api/labels/video1.avi" + q, headers=reviewer, json=body).status_code == 200
    got = app_client.get("/api/labels/video1.avi" + q, headers=reviewer).json()
    assert got["label"]["release_time"] == 1.2 and got["dataset"] == "aboda"
    r = app_client.put("/api/labels/video2.avi" + q, headers=reviewer, json=dict(abandoned=False, frame_size=[160, 120]))
    assert r.status_code == 200 and r.json()["abandoned"] is False
    assert app_client.get("/api/labels/videos" + q, headers=reviewer).json()["labelled"] == 2
    # unknown names and sets
    assert app_client.get("/api/labels/..%2Fx.avi" + q, headers=reviewer).status_code == 404
    assert app_client.get("/api/labels/videos?dataset=other", headers=reviewer).status_code == 404
    # MIVIA still needs a release time
    mivia = app_client.get("/api/labels/videos", headers=reviewer).json()["videos"][0]["video_id"]
    r = app_client.put(f"/api/labels/{mivia}", headers=reviewer, json=dict(visible=False, frame_size=[1280, 720]))
    assert r.status_code == 422


def _eval_module():
    path = Path(__file__).resolve().parents[1] / "evaluation" / "external_drop_eval.py"
    spec = importlib.util.spec_from_file_location("external_drop_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_judge():
    judge = _eval_module().judge
    label = dict(abandoned=True, release_time=10.0, box=[100, 100, 150, 150], visible=True)   # older one-item label
    good = dict(release=11.0, box=[105, 105, 150, 155], score=0.5)
    far = dict(release=30.0, box=[400, 10, 430, 40], score=0.9)
    r = judge(label, [far, good])
    assert r["found"] == 1 and r["items"] == 1 and not r["top_hit"] and r["extra"] == 1
    assert r["item_results"][0]["time_error_s"] == 1.0
    assert judge(label, [])["found"] == 0 and judge(label, [])["hit"] is False
    hidden = dict(abandoned=True, release_time=10.0, box=None, visible=False)
    assert judge(hidden, [dict(release=12.5, box=[0, 0, 5, 5], score=1)])["hit"]
    assert judge(hidden, [dict(release=14.0, box=[0, 0, 5, 5], score=1)])["hit"] is False
    nothing = dict(abandoned=False, release_time=None, box=None)
    assert judge(nothing, [good])["extra"] == 1 and judge(nothing, [good])["hit"] is None
    json.dumps(r)


def test_judge_several_items_one_drop_each():
    judge = _eval_module().judge
    a, b = [100, 100, 150, 150], [300, 100, 350, 150]
    label = dict(abandoned=True, objects=[dict(release_time=10.0, box=a, visible=True),
                                          dict(release_time=20.0, box=b, visible=True)])
    on_a = dict(release=10.5, box=[102, 102, 150, 150], score=0.9)
    on_a_again = dict(release=12.0, box=[100, 100, 148, 152], score=0.8)   # a duplicate is a false alarm
    on_b = dict(release=21.0, box=[300, 100, 352, 150], score=0.4)
    r = judge(label, [on_b, on_a_again, on_a])
    assert r["items"] == 2 and r["found"] == 2 and r["extra"] == 1 and r["top_hit"]
    assert [x["time_error_s"] for x in r["item_results"]] == [0.5, 1.0]
    only_a = judge(label, [on_a])
    assert only_a["found"] == 1 and [x["found"] for x in only_a["item_results"]] == [True, False]


def test_several_items_saved_sorted_and_first_copied(ext, tmp_path):
    rec = labels.save_external("aboda", "video1.avi", True, frame_size=(160, 120), items=[
        dict(release_time=2.0, box=[60, 20, 90, 50], visible=True),
        dict(release_time=0.5, box=[10, 20, 40, 50], visible=True, action_start=0.2, action_end=1.0),
        dict(release_time=1.0, box=None, visible=False)])
    assert [o["release_time"] for o in rec["objects"]] == [0.5, 1.0, 2.0]          # sorted by time
    assert rec["release_time"] == 0.5 and rec["box"] == [10.0, 20.0, 40.0, 50.0]    # first item copied on top
    assert len(labels.objects(labels.load_external("aboda", "video1.avi"))) == 3
    with pytest.raises(ValueError, match="Item 2"):
        labels.save_external("aboda", "video1.avi", True, frame_size=(160, 120), items=[
            dict(release_time=0.5, box=[10, 20, 40, 50], visible=True), dict(release_time=1.0, box=None, visible=True)])
    with pytest.raises(ValueError):
        labels.save_external("aboda", "video1.avi", True, frame_size=(160, 120), items=[])
    # an older label (no "objects") still reads as one item; "nothing left" reads as none
    assert labels.objects(dict(release_time=3.0, box=[1, 2, 3, 4], visible=True)) == [
        dict(release_time=3.0, box=[1, 2, 3, 4], visible=True, action_start=None, action_end=None)]
    assert labels.objects(dict(abandoned=False, release_time=None)) == []


def test_api_several_items(ext, app_client, reviewer):
    q = "?dataset=aboda"
    body = dict(frame_size=[160, 120], abandoned=True, objects=[
        dict(release_time=1.0, box=[5, 5, 40, 40]), dict(release_time=2.0, box=[60, 5, 100, 40])])
    r = app_client.put("/api/labels/video10.avi" + q, headers=reviewer, json=body)
    assert r.status_code == 200 and len(r.json()["objects"]) == 2
    got = app_client.get("/api/labels/video10.avi" + q, headers=reviewer).json()["label"]
    assert [o["release_time"] for o in got["objects"]] == [1.0, 2.0]
    body["objects"][1]["box"] = None
    assert app_client.put("/api/labels/video10.avi" + q, headers=reviewer, json=body).status_code == 422

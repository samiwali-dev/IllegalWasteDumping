import pytest

pytestmark = pytest.mark.mivia

from wastewatch import config, protocol


@pytest.fixture()
def client(app_client, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LABELS_V4", tmp_path / "labels")
    return app_client


def _test_id():
    return sorted(protocol.test_ids())[0]


def _dumping(split):
    return next(v for v in protocol.development_videos() if v.label == 1 and v.split == split)


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


@pytest.mark.parametrize("route", ["/api/labels/{}", "/api/labels/video/{}", "/api/samples/{}/video"])
def test_test_videos_are_refused(client, admin, route):
    assert client.get(route.format(_test_id())).status_code == 403
    assert client.get(route.format(_test_id()), headers=admin).status_code == 403


def test_put_label_refuses_test_video(client, admin):
    r = client.put(f"/api/labels/{_test_id()}", headers=admin, json=dict(release_time=1, visible=False, frame_size=[1280, 720]))
    assert r.status_code == 403
    assert not (config.LABELS_V4.exists() and any(config.LABELS_V4.iterdir()))


def test_labels_need_reviewer(client, viewer):
    assert client.get("/api/labels/videos").status_code == 401
    assert client.get("/api/labels/videos", headers=viewer).status_code == 403


def test_list_has_only_development_dumping_videos(client, reviewer):
    data = client.get("/api/labels/videos", headers=reviewer).json()
    ids = {v["video_id"] for v in data["videos"]}
    assert data["total"] == 200 and not ids & protocol.test_ids()
    assert data["videos"][0]["split"] == "validation"  # validation first


def test_save_and_reload_label(client, reviewer):
    v = _dumping("validation")
    r = client.put(f"/api/labels/{v.video_id}", headers=reviewer,
                   json=dict(release_time=3.25, visible=True, box=[100, 50, 40, 10], frame_size=[1280, 720]))
    assert r.status_code == 200
    saved = client.get(f"/api/labels/{v.video_id}", headers=reviewer).json()["label"]
    assert saved["box"] == [40.0, 10.0, 100.0, 50.0] and saved["release_time"] == 3.25 and saved["labeller"] == "rev"
    assert client.get("/api/labels/videos", headers=reviewer).json()["labelled"] == 1


def test_action_span_and_kind(client, reviewer):
    v = _dumping("validation")
    r = client.put(f"/api/labels/{v.video_id}", headers=reviewer,
                   json=dict(release_time=3.0, visible=False, frame_size=[1280, 720], action_start=2.1, action_end=4.6,
                             kind="dumping"))
    assert r.status_code == 200
    saved = client.get(f"/api/labels/{v.video_id}", headers=reviewer).json()["label"]
    assert (saved["action_start"], saved["action_end"], saved["kind"]) == (2.1, 4.6, "dumping")


@pytest.mark.parametrize("extra", [dict(action_start=3.5, action_end=4.0),   # release before the span
                                   dict(action_start=4.0, action_end=2.0),   # span reversed
                                   dict(kind="maybe")])
def test_bad_action_span_or_kind(client, reviewer, extra):
    v = _dumping("fit")
    r = client.put(f"/api/labels/{v.video_id}", headers=reviewer,
                   json=dict(release_time=3.0, visible=False, frame_size=[1280, 720], **extra))
    assert r.status_code == 422


def test_old_label_without_span_still_valid(client, reviewer):
    v = _dumping("fit")
    r = client.put(f"/api/labels/{v.video_id}", headers=reviewer, json=dict(release_time=1, visible=False, frame_size=[1280, 720]))
    assert r.status_code == 200 and r.json()["action_start"] is None and r.json()["kind"] is None


def test_visible_label_needs_box(client, reviewer):
    v = _dumping("fit")
    r = client.put(f"/api/labels/{v.video_id}", headers=reviewer, json=dict(release_time=1, visible=True, frame_size=[1280, 720]))
    assert r.status_code == 422


def test_normal_video_cannot_be_labelled(client, reviewer):
    v = next(v for v in protocol.development_videos() if v.label == 0)
    r = client.put(f"/api/labels/{v.video_id}", headers=reviewer, json=dict(release_time=1, visible=False, frame_size=[1280, 720]))
    assert r.status_code == 422


def test_body_limit(client, reviewer):
    v = _dumping("fit")
    r = client.put(f"/api/labels/{v.video_id}", content=b"x" * (2 * 1024 * 1024),
                   headers={"content-type": "application/json", **reviewer})
    assert r.status_code == 413


def test_sample_analysis_refuses_test_video(client, reviewer):
    assert client.post("/api/analyses/sample", headers=reviewer, json=dict(video_id=_test_id())).status_code == 403
    assert client.post("/api/analyze/sample", headers=reviewer, json=dict(video_id=_test_id())).status_code == 403


def test_samples_are_validation_only(client, viewer):
    ids = {s["video_id"] for s in client.get("/api/samples", headers=viewer).json()["samples"]}
    assert ids == {v.video_id for v in protocol.validation_videos()}


def test_evidence_path_traversal_blocked(client):
    assert client.get("/api/evidence/..%2F..%2Fconfig.py").status_code == 404


def test_catalog(client):
    data = client.get("/api/catalog").json()
    assert set(data["bins"]) == {"recyclable", "organic", "general", "hazardous"}
    assert any(i["id"] == "plastic_container" and i["support"] == "trained" for i in data["items"])
    assert any(i["id"] == "pen" and i["support"] == "open_vocabulary" for i in data["items"])


def test_mivia_several_items(client, admin):
    v = _dumping("validation")
    body = dict(frame_size=[1280, 720], kind="dumping", objects=[
        dict(release_time=2.0, box=[10, 10, 60, 60]), dict(release_time=1.0, visible=False)])
    r = client.put(f"/api/labels/{v.video_id}", headers=admin, json=body)
    assert r.status_code == 200, r.text
    rec = r.json()
    assert [o["release_time"] for o in rec["objects"]] == [1.0, 2.0] and rec["visible"] is False  # first = earliest
    assert client.put(f"/api/labels/{v.video_id}", headers=admin,
                      json=dict(frame_size=[1280, 720], objects=[])).status_code == 422

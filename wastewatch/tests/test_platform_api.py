"""Accounts, roles, settings, incidents, media links, analytics, exports and a real analysis job."""
import time

import pytest

from wastewatch import config, incidents, protocol, security


def _make_incident(source=None, status="pending", item=None, video_time=5.0, box=(10, 10, 50, 50), analysis_id=None):
    iid = incidents.new_id()
    (config.INCIDENTS / iid).mkdir(parents=True, exist_ok=True)
    import cv2, numpy as np
    cv2.imwrite(str(config.INCIDENTS / iid / "snapshot.jpg"), np.zeros((20, 20, 3), np.uint8))
    return incidents.create(incident_id=iid, analysis_id=analysis_id, source=source or dict(id=None, name="Test camera", zone="Mina-A"),
                            origin="video", video_time=video_time, start_time=video_time - 1, end_time=video_time + 1,
                            interpretation="left_behind", confidence=0.8, action_score=0.7,
                            item=item or dict(item_id="plastic_bottle", name_en="Plastic bottle", name_ar="قارورة بلاستيك",
                                              bin="recyclable", confidence=0.6),
                            box=list(box), frame_size=[640, 360], status=status, mode="balanced",
                            evidence=dict(files=dict(snapshot="snapshot.jpg")), details={})


# ------------------------------------------------------------------ accounts and roles

def test_login_wrong_password(app_client):
    assert app_client.post("/api/auth/login", json=dict(username="admin", password="nope")).status_code == 401


def test_me_and_roles(app_client, admin, reviewer, viewer):
    assert app_client.get("/api/auth/me", headers=viewer).json()["role"] == "viewer"
    assert app_client.get("/api/users").status_code == 401
    assert app_client.get("/api/users", headers=reviewer).status_code == 403
    assert len(app_client.get("/api/users", headers=admin).json()) >= 3


@pytest.mark.mivia
def test_viewer_cannot_submit_analysis(app_client, viewer):
    v = protocol.validation_videos()[0]
    assert app_client.post("/api/analyses/sample", headers=viewer, json=dict(video_id=v.video_id)).status_code == 403


def test_create_user_validation(app_client, admin):
    assert app_client.post("/api/users", headers=admin, json=dict(username="x", password="short", role="viewer")).status_code == 422
    assert app_client.post("/api/users", headers=admin, json=dict(username="x y", password="long-enough-pw", role="viewer")).status_code == 422
    r = app_client.post("/api/users", headers=admin, json=dict(username="new.user", password="long-enough-pw", role="viewer"))
    assert r.status_code == 200 and r.json()["role"] == "viewer"


def test_admin_cannot_demote_self(app_client, admin):
    me = app_client.get("/api/auth/me", headers=admin).json()
    assert app_client.patch(f"/api/users/{me['id']}", headers=admin, json=dict(role="viewer")).status_code == 422


def test_password_hash_is_salted():
    a, b = security.hash_password("same-password"), security.hash_password("same-password")
    assert a != b and security.verify_password("same-password", a) and not security.verify_password("other", a)


def test_initial_admin_password_not_exposed(app_client):
    health = app_client.get("/api/health").text
    assert "admin-password-for-tests" not in health


# ------------------------------------------------------------------ settings

def test_settings_validation(app_client, admin, viewer):
    assert app_client.put("/api/settings", headers=viewer, json={"analysis.event_threshold": 0.6}).status_code == 403
    assert app_client.put("/api/settings", headers=admin, json={"analysis.event_threshold": 5}).status_code == 422
    assert app_client.put("/api/settings", headers=admin, json={"nope": 1}).status_code == 422
    assert app_client.put("/api/settings", headers=admin, json={"privacy.mask_faces": "yes"}).status_code == 422
    r = app_client.put("/api/settings", headers=admin, json={"analysis.event_threshold": 0.55, "evidence.pre_seconds": 3})
    assert r.status_code == 200 and r.json()["values"]["analysis.event_threshold"] == 0.55
    app_client.put("/api/settings", headers=admin, json={"analysis.event_threshold": 0.5})


def test_partial_invalid_update_changes_nothing(app_client, admin):
    before = app_client.get("/api/settings", headers=admin).json()["values"]["evidence.post_seconds"]
    r = app_client.put("/api/settings", headers=admin, json={"evidence.post_seconds": 7, "analysis.max_events": 999})
    assert r.status_code == 422
    assert app_client.get("/api/settings", headers=admin).json()["values"]["evidence.post_seconds"] == before


# ------------------------------------------------------------------ incidents, review, duplicates

def test_incident_review_flow(app_client, reviewer, viewer):
    inc = _make_incident()
    r = app_client.get(f"/api/incidents/{inc['id']}", headers=viewer)
    assert r.status_code == 200 and r.json()["status"] == "pending"
    assert app_client.post(f"/api/incidents/{inc['id']}/review", headers=viewer, json=dict(status="verified")).status_code == 403
    assert app_client.post(f"/api/incidents/{inc['id']}/review", headers=reviewer, json=dict(status="bogus")).status_code == 422
    r = app_client.post(f"/api/incidents/{inc['id']}/review", headers=reviewer,
                        json=dict(status="verified", note="clear drop", corrected_item_id="can"))
    assert r.status_code == 200 and r.json()["status"] == "verified" and r.json()["item_id"] == "can"
    hist = app_client.get(f"/api/incidents/{inc['id']}", headers=viewer).json()["history"]
    assert hist[-1]["from_status"] == "pending" and hist[-1]["to_status"] == "verified" and hist[-1]["username"] == "rev"


def test_live_duplicates_are_linked():
    src = dict(id=None, name="Dup camera", zone="")
    iid1, iid2 = incidents.new_id(), incidents.new_id()
    common = dict(analysis_id=None, source=src, origin="live", video_time=1.0, start_time=0, end_time=1, interpretation="unclear",
                  confidence=0.6, action_score=None, item=None, box=[10, 10, 50, 50], frame_size=[640, 360], status="uncertain",
                  mode="live", evidence={}, details={})
    a = incidents.create(incident_id=iid1, **common)
    b = incidents.create(incident_id=iid2, **common)
    assert a["duplicate_of"] is None and b["duplicate_of"] == iid1


def test_search_filters_and_pagination(app_client, viewer):
    for _ in range(3):
        _make_incident(source=dict(id=None, name="Paging camera", zone="Arafat"))
    r = app_client.get("/api/incidents", headers=viewer, params=dict(source="Paging camera", per_page=2, page=1)).json()
    assert r["total"] == 3 and len(r["items"]) == 2
    r2 = app_client.get("/api/incidents", headers=viewer, params=dict(source="Paging camera", per_page=2, page=2)).json()
    assert len(r2["items"]) == 1
    assert app_client.get("/api/incidents", headers=viewer, params=dict(q="Plastic")).json()["total"] >= 3


def test_signed_media_links(app_client, viewer):
    inc = _make_incident()
    url = app_client.get(f"/api/incidents/{inc['id']}", headers=viewer).json()["media"]["snapshot"]
    assert app_client.get(url).status_code == 200
    assert app_client.get(url.replace("sig=", "sig=0")).status_code == 403            # tampered
    path = url.split("?")[0]
    assert app_client.get(path).status_code == 403                                     # unsigned
    expired = security.sign(path, ttl=-10)
    assert app_client.get(expired).status_code == 403
    other = security.sign(f"/api/media/incidents/{inc['id']}/..%2F..%2Fsecret.key")
    assert app_client.get(other).status_code in (403, 404)


@pytest.mark.mivia
def test_exports(app_client, viewer):
    _make_incident()
    csv_r = app_client.get("/api/incidents/export.csv", headers=viewer)
    assert csv_r.status_code == 200 and csv_r.text.startswith("id,detected_at,status")
    js = app_client.get("/api/incidents/export.json", headers=viewer)
    assert js.status_code == 200 and isinstance(js.json(), list)
    inc = _make_incident()
    pdf = app_client.get(f"/api/incidents/{inc['id']}/report.pdf", headers=viewer)
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    period = app_client.get("/api/reports/period.pdf?days=7", headers=viewer)
    assert period.status_code == 200 and period.content[:4] == b"%PDF"
    assert app_client.get("/api/reports/evaluation.pdf").content[:4] == b"%PDF"


def test_analytics_counts_real_incidents(app_client, viewer, reviewer):
    src = dict(id=None, name="Analytics camera", zone="Muzdalifah-1")
    a = _make_incident(source=src)
    b = _make_incident(source=src, box=(200, 200, 260, 260))
    app_client.post(f"/api/incidents/{b['id']}/review", headers=reviewer, json=dict(status="false_positive"))
    data = app_client.get("/api/analytics?days=30", headers=viewer).json()
    zone = next(z for z in data["zones"] if z["zone"] == "Muzdalifah-1")
    assert zone["total"] == 2 and zone.get("false_positive") == 1
    assert data["totals"]["detected"] >= 2 and len(data["by_hour"]) == 24


def test_retention_purges_old_incidents():
    from wastewatch import db
    inc = _make_incident()
    with db.tx() as con:
        con.execute("UPDATE incidents SET detected_at = '2000-01-01T00:00:00+00:00' WHERE id = ?", (inc["id"],))
    assert incidents.purge_older_than(30) >= 1
    assert incidents.get(inc["id"]) is None and not (config.INCIDENTS / inc["id"]).exists()


def test_delete_needs_admin(app_client, reviewer, admin):
    inc = _make_incident()
    assert app_client.delete(f"/api/incidents/{inc['id']}", headers=reviewer).status_code == 403
    assert app_client.delete(f"/api/incidents/{inc['id']}", headers=admin).status_code == 200


# ------------------------------------------------------------------ uploads

def test_upload_rejects_non_video(app_client, reviewer):
    r = app_client.post("/api/analyses", headers=reviewer, files=dict(video=("evil.exe", b"MZ" * 100, "application/octet-stream")))
    assert r.status_code == 415
    r = app_client.post("/api/analyses", headers=reviewer, files=dict(video=("fake.mp4", b"\x00" * 5000, "video/mp4")))
    assert r.status_code == 415                      # content is not a video container
    playlist = b"#EXTM3U\n#EXTINF:10,\nfile:../../datasets/x.mp4\n" * 50
    r = app_client.post("/api/analyses", headers=reviewer, files=dict(video=("x.mp4", playlist, "video/mp4")))
    assert r.status_code == 415                      # a playlist named .mp4 must not reach the decoder
    broken = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 5000
    r = app_client.post("/api/analyses", headers=reviewer, files=dict(video=("broken.mp4", broken, "video/mp4")))
    assert r.status_code == 422                      # looks like MP4 but does not decode


def test_login_is_limited_after_repeated_failures(app_client):
    from wastewatch import security
    security._FAILS.clear()
    for _ in range(security.MAX_FAILS):
        r = app_client.post("/api/auth/login", json=dict(username="nobody-here", password="wrong-password-1"))
        assert r.status_code == 401
    r = app_client.post("/api/auth/login", json=dict(username="nobody-here", password="wrong-password-1"))
    assert r.status_code == 429
    security._FAILS.clear()


def test_csv_cells_cannot_be_formulas():
    from wastewatch.reporting.exports import incidents_csv
    text = incidents_csv([dict(id="INC-1", source_name='=HYPERLINK("http://x")', zone="+1", confidence=0.5)])
    assert "'=HYPERLINK" in text and "'+1" in text


def test_incident_delete_refuses_odd_ids(app_client):
    from wastewatch import incidents
    assert incidents.delete("..") is False and incidents.delete("../x") is False


@pytest.mark.mivia
def test_bad_mode_rejected(app_client, reviewer):
    v = protocol.validation_videos()[0]
    assert app_client.post("/api/analyses/sample", headers=reviewer, json=dict(video_id=v.video_id, mode="turbo")).status_code == 422


@pytest.mark.mivia
def test_public_reports_and_datasets(app_client):
    ev = app_client.get("/api/evaluation").json()
    ids = {r["id"] for r in ev["classification"]}
    assert {"svm", "mlp", "movinet_clip", "movinet_window", "hybrid"} <= ids
    assert any(r["id"] == "locator" for r in ev["not_evaluated"])
    svm = next(r for r in ev["classification"] if r["id"] == "svm")
    assert svm["confusion"]["tp"] + svm["confusion"]["fn"] == 40 and svm["curves"]["roc"][0] == [0.0, 0.0]
    ds = app_client.get("/api/datasets").json()
    assert ds["mivia"]["splits"]["fit"]["videos"] == 320 and ds["mivia"]["splits"]["test"]["videos"] == 100


# ------------------------------------------------------------------ end-to-end analysis job on a real validation video (GPU/CPU)

@pytest.mark.slow
@pytest.mark.mivia
def test_real_analysis_job(app_client, reviewer, viewer):
    v = min((x for x in protocol.validation_videos() if x.label == 1), key=lambda x: x.duration)
    job = app_client.post("/api/analyses/sample", headers=reviewer, json=dict(video_id=v.video_id, mode="fast")).json()
    deadline = time.time() + 600
    while time.time() < deadline:
        a = app_client.get(f"/api/analyses/{job['id']}", headers=viewer).json()
        if a["status"] in ("done", "failed", "cancelled"):
            break
        time.sleep(1)
    assert a["status"] == "done", a.get("error")
    r = a["result"]
    assert r["coverage"]["frames_decoded"] > 0 and r["timeline"] and set(r["models"]) == {"svm", "mlp", "movinet_clip", "movinet_window"}
    assert 0 <= r["decision"]["video_probability"] <= 1
    for e in r["events"]:
        assert e["verdict"] in ("littering_candidate", "uncertain", "dismissed")
        if e.get("incident_id"):
            inc = app_client.get(f"/api/incidents/{e['incident_id']}", headers=viewer).json()
            assert inc["evidence"]["files"] and app_client.get(next(iter(inc["media"].values()))).status_code == 200
    assert app_client.get(f"/api/analyses/{job['id']}/export.pdf", headers=viewer).content[:4] == b"%PDF"
    assert app_client.get(f"/api/analyses/{job['id']}/export.csv", headers=viewer).status_code == 200
    assert a["video_url"] and app_client.get(a["video_url"]).status_code == 200
    hist = app_client.get("/api/analyses", headers=viewer).json()
    assert any(h["id"] == job["id"] for h in hist)


@pytest.mark.mivia
def test_cancel_queued_job(app_client, reviewer):
    from wastewatch import jobs
    jobs.stop()                               # hold the worker so the job stays queued
    time.sleep(0.2)
    v = protocol.validation_videos()[1]
    job = app_client.post("/api/analyses/sample", headers=reviewer, json=dict(video_id=v.video_id)).json()
    assert app_client.post(f"/api/analyses/{job['id']}/cancel", headers=reviewer).json()["ok"]
    assert jobs.get(job["id"])["status"] == "cancelled"
    assert app_client.post(f"/api/analyses/{job['id']}/cancel", headers=reviewer).status_code == 409
    jobs.start()


def test_cancel_running_job_reaches_worker_through_database(tmp_path):
    """A cancel sent to any server process is seen by the worker: it lives in the database, not in memory."""
    from wastewatch import db, jobs
    aid = jobs.new_id()
    with db.tx() as con:
        sid = jobs.source_for(con, "test", "upload")
        con.execute("INSERT INTO analyses (id, source_id, video_name, video_path, mode, models, status, stage, delete_video, "
                    "created_by, created_at) VALUES (?, ?, 'x.mp4', '', 'balanced', '[]', 'running', 'timeline', 0, NULL, ?)",
                    (aid, sid, db.now()))
    check = jobs._cancel_check(aid, every_s=0)
    assert check() is False
    assert jobs.cancel(aid) and jobs.get(aid)["status"] == "cancelled"
    assert check() is True
    jobs._update(aid, status="done", stage="done")          # a late "done" never overwrites the cancel
    assert jobs.get(aid)["status"] == "cancelled"
    assert jobs.cancel(aid) is False

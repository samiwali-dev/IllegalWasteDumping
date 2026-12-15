"""Local no-login: requests made on this computer act as the first admin without a token;
anything that arrives over the network, through a proxy or tunnel, or from another website does not."""
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from wastewatch import config
from wastewatch.api.app import app


@pytest.fixture
def local(app_client):                      # app_client: start-up (migrations, first admin) already ran
    return TestClient(app, base_url="http://localhost:8000", client=("127.0.0.1", 51000))


def test_local_request_is_admin_without_token(local):
    r = local.get("/api/auth/me")
    assert r.status_code == 200, r.text
    assert r.json()["role"] == "admin" and r.json()["local"] is True
    assert local.get("/api/labels/videos").status_code == 200
    assert local.get("/api/settings").status_code == 200


def test_ipv6_loopback_and_localhost_origin(app_client):
    c = TestClient(app, base_url="http://127.0.0.1:8000", client=("::1", 51000))
    assert c.get("/api/auth/me", headers={"Origin": "http://localhost:8081"}).status_code == 200


@pytest.mark.parametrize("headers", [
    {"X-Forwarded-For": "203.0.113.9"},           # reverse proxy
    {"Cf-Connecting-IP": "203.0.113.9"},          # Cloudflare tunnel
    {"Forwarded": "for=203.0.113.9"},
    {"X-Real-IP": "203.0.113.9"},
    {"Host": "evil.example"},                     # DNS rebinding
    {"Host": "192.168.1.20:8000"},                # LAN address of this computer
    {"Origin": "https://evil.example"},           # another website in the user's browser
    {"Origin": "http://localhost.evil.example"},
    {"Origin": "null"},
])
def test_not_local_needs_sign_in(local, headers):
    assert local.get("/api/auth/me", headers=headers).status_code == 401


def test_network_peer_needs_sign_in(app_client):
    lan = TestClient(app, base_url="http://localhost:8000", client=("192.168.1.30", 51000))
    assert lan.get("/api/auth/me").status_code == 401
    assert app_client.get("/api/auth/me").status_code == 401        # default test client is not loopback


def test_token_still_wins(local, viewer):
    r = local.get("/api/auth/me", headers=viewer)
    assert r.json()["username"] == "view" and "local" not in r.json()


def test_can_be_turned_off(local, monkeypatch):
    monkeypatch.setattr(config, "LOCAL_NO_LOGIN", False)
    assert local.get("/api/auth/me").status_code == 401


def test_websocket_local_and_tunnel(local):
    with local.websocket_connect("ws://localhost:8000/api/streams/none/ws") as ws:     # local: passes auth, stream unknown
        assert ws.receive_json()["message"] == "No such stream"
    with local.websocket_connect("ws://localhost:8000/api/streams/none/ws", headers={"Cf-Connecting-IP": "203.0.113.9"}) as ws:
        assert ws.receive_json()["message"] == "Sign in required"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_live_session_survives_a_frame_that_fails(local, monkeypatch):
    from wastewatch import live
    calls = []

    def flaky(self, jpeg, t):
        calls.append(t)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return [dict(type="score", t=t, score=0.1)]
    monkeypatch.setattr(live.LiveSession, "add_jpeg", flaky)
    with local.websocket_connect("ws://localhost:8000/api/live?source_name=test") as ws:
        ws.send_text('{"t": 0.0}'); ws.send_bytes(b"x")
        assert ws.receive_json()["type"] == "error"           # reported, connection kept
        ws.send_text('{"t": 0.125}'); ws.send_bytes(b"y")
        msgs = [ws.receive_json() for _ in range(2)]
        assert any(m["type"] == "score" and m["t"] == 0.125 for m in msgs)
    assert calls == [0.0, 0.125]

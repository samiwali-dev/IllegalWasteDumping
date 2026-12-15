"""Server-side stream delivery: messages keep flowing past the ring-buffer size, and an alert produced
after the last frame of a recording is still published."""
from collections import deque

from wastewatch.live import StreamMonitor


class FakeSession:
    def __init__(self):
        self.locating = False
        self.outbox = deque()

    def _drain(self):
        out = list(self.outbox)
        self.outbox.clear()
        return out


def test_reader_keeps_receiving_after_the_buffer_wraps():
    mon = StreamMonitor("unused.mp4", FakeSession())
    seen, got = 0, []
    for i in range(500):
        mon.publish(dict(type="score", n=i))
        if i % 50 == 49:
            seen, new = mon.since(seen)
            got += [m["n"] for m in new]
    assert got == list(range(500))             # nothing lost or repeated although the deque holds 200


def test_late_alert_is_flushed_when_a_recording_ends():
    session = FakeSession()
    session.outbox.append(dict(type="alert", t=8.4))
    mon = StreamMonitor("unused.mp4", session)
    mon.flush(timeout=1)
    _, new = mon.since(0)
    assert new == [dict(type="alert", t=8.4)]

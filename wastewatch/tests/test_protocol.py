import pytest

pytestmark = pytest.mark.mivia

from wastewatch import protocol


def test_split_sizes_and_balance():
    fit, val = protocol.fit_videos(), protocol.validation_videos()
    assert (len(fit), len(val), len(protocol.test_ids())) == (320, 80, 100)
    assert sum(v.label for v in val) == 40 and sum(v.label for v in fit) == 160


def test_split_matches_previous_versions():
    """v4 must use exactly the v1-v3 fit/validation split so results are comparable.
    The v1-v3 split was saved to v1_v3_split.json when that code was removed."""
    import json
    from pathlib import Path
    old = json.loads((Path(__file__).with_name("v1_v3_split.json")).read_text(encoding="utf-8"))
    assert {v.video_id for v in protocol.fit_videos()} == set(old["fit"])
    assert {v.video_id for v in protocol.validation_videos()} == set(old["validation"])


def test_no_test_video_in_development():
    dev = {v.video_id for v in protocol.development_videos()}
    assert not dev & protocol.test_ids()


def test_require_refuses_test_videos():
    test_id = sorted(protocol.test_ids())[0]
    with pytest.raises(protocol.ProtocolError):
        protocol.require(test_id)
    with pytest.raises(protocol.ProtocolError):
        protocol.require(test_id.replace(".mp4", ""))


def test_require_checks_split():
    v = protocol.validation_videos()[0]
    assert protocol.require(v.video_id, "validation") == v
    with pytest.raises(protocol.ProtocolError):
        protocol.require(v.video_id, "fit")


def test_final_records_need_acknowledgement():
    with pytest.raises(protocol.ProtocolError):
        protocol.final_test_records("yes")


def test_event_time_only_for_dumping():
    for v in protocol.development_videos():
        assert (v.event_time is None) == (v.label == 0) or v.label == 1

import numpy as np

from algorithms.common import geometry as G
from algorithms.locator import tracks as T
from algorithms.people_detector.actors import ActorFrame
from algorithms.locator.locator import DEFAULT_WEIGHTS, FEATURES, nearness, score, touching


def test_geometry():
    assert G.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert G.iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert G.gap([0, 0, 10, 10], [[15, 0, 20, 10]]) == 5.0
    assert G.gap([0, 0, 10, 10], [[5, 5, 20, 20]]) == 0.0
    assert G.gap([0, 0, 10, 10], []) == float("inf")
    assert G.inside_fraction([2, 2, 4, 4], [0, 0, 10, 10]) == 1.0


def test_link_keeps_identity_through_occlusion():
    obs = lambda k, x: T.Observation(k, k / 10, [x, 10, x + 10, 20], "blob")
    frames = [[obs(0, 0)], [obs(1, 1)], [], [], [obs(4, 2)], [obs(5, 100)]]
    tracks = T.link(frames, max_gap=5)
    assert len(tracks) == 2
    assert [o.k for o in tracks[0].obs] == [0, 1, 4]


def test_blob_that_is_part_of_actor_is_dropped():
    bg = np.full((100, 200, 3), 100, np.float32)
    frame = bg.astype(np.uint8).copy()
    frame[40:60, 50:70] = 250           # new object
    frame[40:60, 120:140] = 250         # inside the person box
    actor = ActorFrame(np.array([[110, 30, 150, 70]], np.float32), np.array([0]), np.array([0]))
    found, unusable = T.blobs(bg, np.ones((100, 200), bool), frame, actor, (0, 0, 200, 100))
    assert not unusable
    assert len(found) == 1 and found[0][0][0] >= 45 and found[0][0][2] <= 75


def test_moving_camera_frame_is_unusable():
    bg = np.zeros((50, 50, 3), np.float32)
    frame = np.full((50, 50, 3), 200, np.uint8)
    frame[:, :25] = 0
    _, unusable = T.blobs(bg, np.ones((50, 50), bool), frame, ActorFrame(), (0, 0, 50, 50))
    assert unusable


def test_default_scoring_prefers_left_behind_object():
    dumped = dict(near_birth=1, actor_left=1, static=1, persist=1, late_birth=1, inside_actor=0, flat=0.1,
                  item_conf=0.5, change=0.7, peak_close=0.9, log_area=0.6)
    old_litter_flicker = dict(dumped, near_birth=0.0, actor_left=0, late_birth=0, peak_close=0.2)
    mosaic = dict(dumped, flat=0.9)
    assert set(DEFAULT_WEIGHTS) == set(FEATURES) | {"bias"}
    assert score(dumped, DEFAULT_WEIGHTS) > score(old_litter_flicker, DEFAULT_WEIGHTS)
    assert score(dumped, DEFAULT_WEIGHTS) > score(mosaic, DEFAULT_WEIGHTS)


def test_merge_sources_attaches_item_to_blob():
    blob = T.Observation(0, 0.0, [10, 10, 50, 50], "blob", change=40)
    item = T.Observation(0, 0.0, [12, 12, 48, 48], "item", item=dict(confidence=0.6, item_id="plastic_bag"))
    merged = T.merge_sources([blob], [item])
    assert len(merged) == 1 and merged[0].item["item_id"] == "plastic_bag"


def test_small_detection_inside_large_region_does_not_name_it():
    region = T.Observation(0, 0.0, [0, 0, 200, 100], "blob", change=40)
    small = T.Observation(0, 0.0, [90, 40, 100, 50], "item", item=dict(confidence=0.9, item_id="cigarette"))
    merged = T.merge_sources([region], [small])
    assert merged[0].item is None and len(merged) == 2


def _actors(*boxes_classes):
    return ActorFrame(np.array([b for b, _ in boxes_classes], np.float32), np.arange(len(boxes_classes)),
                      np.array([c for _, c in boxes_classes], np.int64))


def test_nearness_is_relative_to_the_actors_size():
    near_person = _actors(([100, 0, 160, 400], 0))     # 400 px tall, close to the camera
    far_person = _actors(([100, 370, 110, 400], 0))    # 30 px tall, far away
    obj = [180, 380, 200, 400]                         # 20 px from either person's box
    assert nearness(obj, near_person) > 0.8 and touching(obj, near_person)
    assert nearness(obj, far_person) < 0.2 and not touching(obj, far_person)
    assert nearness([160, 380, 180, 400], far_person) < 0.3 < nearness([110, 380, 115, 400], far_person)


def test_vehicle_counts_less_than_a_person():
    obj = [200, 380, 220, 400]
    person, car = _actors(([140, 100, 200, 400], 0)), _actors(([0, 100, 200, 400], 2))
    assert nearness(obj, person) == 1.0 and 0 < nearness(obj, car) < 1.0
    assert nearness(obj, ActorFrame()) == 0.0


def test_object_dropped_where_a_person_stood_is_not_absorbed_into_the_background():
    h, w, n = 40, 60, 40
    times = np.arange(n) / 10.0
    frames, masks = [], np.zeros((n, h, w), bool)
    for k in range(n):
        f = np.full((h, w, 3), 100, np.uint8)
        if k < 20:
            masks[k, 10:30, 20:30] = True           # a person stands here for the first 2 s ...
            f[10:30, 20:30] = 200
        else:
            masks[k, 10:30, 40:50] = True if k < 22 else False   # ... then walks away
            f[25:30, 22:28] = 30                     # leaving a dark object at their feet for the rest of the clip
        frames.append(f)
    bg, valid = T.background(frames, masks, early_seconds=1.5, times=times + 7.0)  # span starts mid-video
    assert valid[27, 25] and abs(float(bg[27, 25, 0]) - 30) < 1     # first free look already shows the object ...
    # ... so this case still cannot be seen; but with 3 clean frames before the drop it must not be absorbed:
    frames2 = [f.copy() for f in frames]
    for k in range(20, 23):
        frames2[k][25:30, 22:28] = 100
        masks[k, 10:30, 20:30] = False
    bg2, _ = T.background(frames2, masks, early_seconds=1.5, times=times + 7.0)
    assert abs(float(bg2[27, 25, 0]) - 100) < 1      # whole-clip median would have been 30 (the object)


def test_actor_keeps_its_id_through_a_short_gap():
    from algorithms.people_detector.actors import assign_ids
    person = lambda x: ActorFrame(np.array([[x, 100, x + 40, 200]], np.float32), np.zeros(1, np.int64), np.zeros(1, np.int64))
    frames = [person(10), person(14), ActorFrame(), ActorFrame(), person(22), person(400)]
    ids = [a.ids[0] for a in assign_ids(frames) if len(a.ids)]
    assert ids[0] == ids[1] == ids[2] and ids[3] != ids[0]     # same person after a 2-frame miss; far jump = new


def test_movers_find_a_travelling_figure_but_not_a_swaying_bush():
    from algorithms.people_detector.actors import MOVER, add_movers
    frames = []
    for k in range(20):
        f = np.full((120, 200, 3), 90, np.uint8)
        f[40:80, 10 + 6 * k:22 + 6 * k] = 220                 # a figure walking right, 6 px per frame
        f[10:30, 160:175] = 220 if k % 2 else 40              # a bush flickering in place
        frames.append(f)
    out = add_movers(frames, [ActorFrame() for _ in frames])
    boxes = [b for a in out for b, c in zip(a.boxes, a.classes) if c == MOVER]
    assert boxes and all(b[0] < 150 for b in boxes)           # the walker only


def _scene_with(actor_frames, track, n):
    from algorithms.locator.locator import Scene
    frames = [np.full((360, 640, 3), 90, np.uint8) for _ in range(n)]
    return Scene(frames, np.arange(n) / 10.0, 1.0, actor_frames, [track], 640, 360)


def test_owner_is_the_person_who_left_the_object_and_walking_away_makes_a_drop():
    from algorithms.locator import locator as L
    n = 40
    actor_frames = []
    for k in range(n):   # person 0 stands at x=100 until frame 15, then walks right; person 1 stays far away
        x = 100 if k < 15 else 100 + 12 * (k - 15)
        actor_frames.append(ActorFrame(np.array([[x, 100, x + 40, 260], [500, 100, 540, 260]], np.float32),
                                       np.array([0, 1]), np.array([0, 0])))
    obs = [T.Observation(k, k / 10.0, [120, 240, 135, 258], "blob", change=60) for k in range(16, n)]
    tr = T.Track(0, obs)
    scene = _scene_with(actor_frames, tr, n)
    own = L.owner(scene, tr)
    assert own["id"] == 0 and L.owner_kind(own["cls"]) == "person"
    f = L.track_features(scene, tr, 1.6)
    assert f["near_birth"] > 0.9 and f["actor_left"] > 0.9 and L.is_drop(f)
    assert L.drop_kind(scene, tr, own, None) == "littering"              # small next to the person
    assert L.drop_kind(scene, tr, own, {"item_id": "garbage_bag"}) == "dumping"
    assert L.drop_kind(scene, tr, dict(own, cls=2), None) == "dumping"     # from a vehicle
    release, _, _ = L.release_and_evidence(scene, tr)
    assert 1.5 <= release <= 2.0                                           # last contact with the owner (gap <= 0.15 h)

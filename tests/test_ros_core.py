"""The memory behind the ROS 2 node, without ROS: when does a missing detection count?"""

import numpy as np
import pytest

from vestige.ros import ObjectMemory
from vestige.ros.core import clear_view

K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
POSE = np.eye(4)  # the camera looks along z
CUP = (0.0, 0.0, 2.0)
WALL = np.full((480, 640), 3.0, np.float32)
S = 1000


def memory(**kw) -> ObjectMemory:
    return ObjectMemory((-5, -5, 0), (5, 5, 5), **kw)


def test_a_clear_look_without_the_thing_lowers_the_belief():
    m = memory()
    m.see(0, [("cup", CUP)], WALL, K, POSE)
    before = m.where("cup")[0]
    m.see(20 * S, [], WALL, K, POSE)
    after = m.where("cup")[0]
    assert before.xyz == pytest.approx(CUP) and after.belief < before.belief


@pytest.mark.parametrize("why", ["blocked", "no depth", "outside", "behind"])
def test_a_look_that_could_not_see_the_place_changes_nothing(why):
    m = memory()
    m.see(0, [("cup", CUP)], WALL, K, POSE)
    before = m.where("cup")[0].belief
    depth, pose = WALL, POSE.copy()
    if why == "blocked":
        depth = np.full_like(WALL, 1.0)
    elif why == "no depth":
        depth = np.zeros_like(WALL)
    elif why == "outside":
        pose[0, 3] = 4.0
    else:
        pose[2, 3] = 4.0
    m.see(20 * S, [], depth, K, pose)
    assert m.where("cup")[0].belief == before


def test_a_fast_camera_does_not_count_one_miss_many_times():
    slow, fast = memory(), memory()
    for m, step in ((slow, 5000), (fast, 33)):
        m.see(0, [("cup", CUP)], WALL, K, POSE)
        for t in range(12 * S, 17 * S, step):
            m.see(t, [], WALL, K, POSE)
    assert fast.where("cup")[0].belief == pytest.approx(slow.where("cup")[0].belief)


def test_one_missed_frame_is_repaired_by_the_next():
    m = memory()
    m.see(0, [("cup", CUP)], WALL, K, POSE)
    before = m.where("cup")[0].belief
    m.see(20 * S, [], WALL, K, POSE)
    m.see(20 * S + 500, [("cup", (0.05, 0, 2.0))], WALL, K, POSE)
    (place,) = m.where("cup")
    assert place.belief == pytest.approx(before) and place.seen_ms == 20 * S + 500


def test_two_cups_are_two_places_and_other_names_do_not_mix():
    m = memory()
    m.see(0, [("cup", CUP), ("cup", (1.0, 0, 2.0)), ("bowl", CUP)], WALL, K, POSE)
    assert len(m.where("cup")) == 2 and len(m.where("bowl")) == 1 and m.where("fork") == []
    assert [p.name for p in m.everything()] == ["bowl", "cup", "cup"]


def test_a_look_at_a_bowl_does_not_count_twice_for_the_cup_beside_it():
    alone, together = memory(), memory()
    alone.see(0, [("cup", CUP)], WALL, K, POSE)
    together.see(0, [("cup", CUP), ("bowl", (0.02, 0, 2.0))], WALL, K, POSE)
    for m in (alone, together):
        m.see(20 * S, [], WALL, K, POSE)
    assert together.where("cup")[0].belief == pytest.approx(alone.where("cup")[0].belief)


def test_the_memory_survives_a_restart_and_a_torn_last_line(tmp_path):
    log = tmp_path / "robot" / "memory.jsonl"
    first = memory(log=log)
    first.see(0, [("cup", CUP)], WALL, K, POSE)
    first.see(20 * S, [], WALL, K, POSE)
    want = first.everything()
    first.close()
    with log.open("a") as f:
        f.write('["looked", "cu')
    second = memory(log=log)
    assert second.everything() == want
    second.see(40 * S, [], WALL, K, POSE)
    second.close()
    third = memory(log=log)
    assert third.everything() == second.everything()
    third.close()


def test_things_outside_the_map_are_ignored_and_bad_corners_refused():
    m = memory()
    m.see(0, [("cup", (9.0, 0, 2.0))], WALL, K, POSE)
    assert m.everything() == []
    with pytest.raises(ValueError):
        ObjectMemory((0, 0, 0), (1, 1, 0))


def test_clear_view_needs_free_line_of_sight():
    assert clear_view(np.array(CUP), WALL, K, POSE)
    assert not clear_view(np.array(CUP), np.full_like(WALL, 1.5), K, POSE)

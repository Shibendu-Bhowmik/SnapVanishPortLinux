"""Lo sfondo pulito deve seguire la stanza in cui ti trovi."""

import unittest

import numpy as np

from local_app import vanish_cam as app
from test_ui_controls import run_camera_loop


NO_WAIT = {
    "SCENE_CHECK_SECONDS": 0.0,
    "SCENE_SETTLE_SECONDS": 0.0,
    "SCENE_GRACE_SECONDS": 0.0,
}


def messages(loop):
    return [
        call.args[0] for call in loop.printed.call_args_list
        if call.args and isinstance(call.args[0], str)
    ]


class SceneMismatchTests(unittest.TestCase):
    def setUp(self):
        self.room = np.full((540, 960, 3), 60, np.uint8)

    def test_same_room_measures_almost_nothing(self):
        self.assertLess(app.scene_mismatch(self.room, self.room.copy()), 2.0)

    def test_a_different_room_exceeds_the_threshold(self):
        other = np.full((540, 960, 3), 180, np.uint8)
        self.assertGreaterEqual(app.scene_mismatch(other, self.room), app.SCENE_CHANGE_THRESHOLD)

    def test_a_person_in_frame_is_not_mistaken_for_a_new_room(self):
        frame = self.room.copy()
        frame[216:, :] = 20  # un corpo vicino alla webcam: 60% del fotogramma
        self.assertLess(app.scene_mismatch(frame, self.room), app.SCENE_CHANGE_THRESHOLD)

    def test_a_lighting_drift_stays_below_the_threshold(self):
        dimmer = np.full((540, 960, 3), 40, np.uint8)
        self.assertLess(app.scene_mismatch(dimmer, self.room), app.SCENE_CHANGE_THRESHOLD)

    def test_frames_of_different_sizes_are_compared(self):
        smaller = np.full((480, 640, 3), 60, np.uint8)
        self.assertLess(app.scene_mismatch(smaller, self.room), 2.0)


class RoomChangeTests(unittest.TestCase):
    def test_moving_to_another_room_rebuilds_the_plate(self):
        # Stanza chiara all'avvio, poi stanza scura: lo sfondo deve seguirla.
        loop = run_camera_loop([0, 0, 0, ord("q")], [50, 200, 200, 200], constants=NO_WAIT)
        self.assertTrue(any("Stanza diversa" in m for m in messages(loop)))
        self.assertEqual(loop.preview[-1].reshape(-1, 3).mean(), 200)

    def test_staying_in_the_same_room_keeps_the_plate(self):
        loop = run_camera_loop([0, 0, ord("q")], [50, 50, 50], constants=NO_WAIT)
        self.assertFalse(any("Stanza diversa" in m for m in messages(loop)))
        self.assertEqual(loop.preview[-1].reshape(-1, 3).mean(), 50)

    def test_same_room_after_a_vanish_does_not_recalibrate(self):
        loop = run_camera_loop(
            [ord("v"), 0, ord("r"), 0, ord("q")], [50, 50, 50, 50, 50], constants=NO_WAIT
        )
        self.assertFalse(any("Stanza diversa" in m for m in messages(loop)))


if __name__ == "__main__":
    unittest.main()

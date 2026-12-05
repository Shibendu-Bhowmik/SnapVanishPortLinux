import unittest
from contextlib import ExitStack
from itertools import chain, repeat
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from local_app import vanish_cam as app
from goku_effect import fingers_on_forehead, forehead_anchor, render_teleport
from test_vanish_cam import hand_points
from test_video_output import arguments

WIDTH, HEIGHT = 640, 480


def face_at(forehead, chin):
    points = [SimpleNamespace(x=forehead[0] / WIDTH, y=forehead[1] / HEIGHT)
              for _ in range(468)]
    points[10] = SimpleNamespace(x=forehead[0] / WIDTH, y=forehead[1] / HEIGHT)
    points[152] = SimpleNamespace(x=chin[0] / WIDTH, y=chin[1] / HEIGHT)
    return points


def normalized(points):
    return [SimpleNamespace(x=float(x) / WIDTH, y=float(y) / HEIGHT, z=0.0)
            for x, y, _ in points]


def hand_with_tips_at(tips_center, fingers=(True, True, False, False), scale=40.0):
    points = hand_points(fingers) * scale
    target = np.array((tips_center[0], tips_center[1], 0.0), dtype=float)
    points += target - points[[8, 12]].mean(axis=0)
    return points


class ForeheadPoseTests(unittest.TestCase):
    def test_anchor_requires_a_plausible_face(self):
        forehead, size = forehead_anchor(face_at((320, 120), (320, 320)), WIDTH, HEIGHT)
        np.testing.assert_allclose(forehead, (320, 120))
        self.assertAlmostEqual(size, 200, delta=1)
        self.assertIsNone(forehead_anchor([], WIDTH, HEIGHT))
        self.assertIsNone(forehead_anchor(face_at((320, 120), (320, 121)), WIDTH, HEIGHT))

    def test_fingertips_must_sit_on_the_forehead(self):
        forehead, size = forehead_anchor(face_at((320, 120), (320, 320)), WIDTH, HEIGHT)
        self.assertTrue(fingers_on_forehead([(314, 118), (330, 122)], forehead, size))
        self.assertFalse(fingers_on_forehead([(314, 300), (330, 310)], forehead, size))
        self.assertFalse(fingers_on_forehead([(314, 118)], forehead, size))

    def test_two_fingers_on_forehead_are_recognised(self):
        face = face_at((320, 120), (320, 320))
        hand = hand_with_tips_at((318, 118))
        self.assertTrue(app.detect_goku_pose([face], [normalized(hand)], WIDTH, HEIGHT))

    def test_fingertips_slightly_low_and_wide_still_fire(self):
        face = face_at((320, 120), (320, 320))  # face height 200 px
        hand = hand_with_tips_at((380, 210))    # 0.54 * height away, 0.45 below
        self.assertTrue(app.detect_goku_pose([face], [normalized(hand)], WIDTH, HEIGHT))

    def test_fist_or_low_hand_does_not_trigger(self):
        face = face_at((320, 120), (320, 320))
        fist = hand_with_tips_at((318, 118), fingers=(False, False, False, False))
        self.assertFalse(app.detect_goku_pose([face], [normalized(fist)], WIDTH, HEIGHT))
        low = hand_with_tips_at((318, 390))
        self.assertFalse(app.detect_goku_pose([face], [normalized(low)], WIDTH, HEIGHT))
        self.assertFalse(app.detect_goku_pose([], [normalized(hand_with_tips_at((318, 118)))],
                                              WIDTH, HEIGHT))


class HoldTests(unittest.TestCase):
    def test_pose_must_be_held(self):
        state = app.AppState(phase="ready")
        self.assertFalse(app.start_goku_on_pose(state, False, 1.0))
        self.assertEqual(state.phase, "ready")
        self.assertTrue(app.start_goku_on_pose(state, True, 1.0))
        self.assertEqual(state.phase, "goku_vanishing")

    def test_recognizer_waits_for_the_hold_window(self):
        face = face_at((320, 120), (320, 320))
        hand = normalized(hand_with_tips_at((318, 118)))
        hands, faces = Mock(), Mock()
        hands.detect_for_video.return_value = SimpleNamespace(hand_landmarks=[hand])
        faces.detect_for_video.return_value = SimpleNamespace(face_landmarks=[face])
        recognizer = app.GokuPoseRecognizer(hands, faces)
        image = app.mp.Image(image_format=app.mp.ImageFormat.SRGB,
                             data=np.zeros((HEIGHT, WIDTH, 3), np.uint8))
        self.assertFalse(recognizer.recognize_pose(image, 0, now=0.0))
        self.assertFalse(recognizer.recognize_pose(image, 40, now=0.2))
        self.assertTrue(recognizer.recognize_pose(image, 80, now=0.3))
        recognizer.close()
        hands.close.assert_called_once()
        faces.close.assert_called_once()

    def test_forehead_anchor_survives_a_brief_face_loss(self):
        face = face_at((320, 120), (320, 320))
        hand = normalized(hand_with_tips_at((318, 118)))
        hands, faces = Mock(), Mock()
        hands.detect_for_video.return_value = SimpleNamespace(hand_landmarks=[hand])
        faces.detect_for_video.side_effect = [
            SimpleNamespace(face_landmarks=[face]),
            SimpleNamespace(face_landmarks=[]),
            SimpleNamespace(face_landmarks=[]),
        ]
        recognizer = app.GokuPoseRecognizer(hands, faces)
        image = app.mp.Image(image_format=app.mp.ImageFormat.SRGB,
                             data=np.zeros((HEIGHT, WIDTH, 3), np.uint8))
        self.assertFalse(recognizer.recognize_pose(image, 0, now=0.0))
        self.assertFalse(recognizer.recognize_pose(image, 40, now=0.10))
        self.assertTrue(recognizer.last_pose)  # face hidden, anchor remembered
        self.assertTrue(recognizer.recognize_pose(image, 80, now=0.30))


class TeleportTests(unittest.TestCase):
    def test_animation_leaves_the_clean_background(self):
        frame = np.full((120, 160, 3), 200, np.uint8)
        background = np.full_like(frame, 20)
        mask = np.zeros((120, 160), np.float32)
        mask[30:110, 50:110] = 1.0
        early = render_teleport(frame, background, mask, 0.02)
        middle = render_teleport(frame, background, mask, 0.5)
        final = render_teleport(frame, background, mask, 1.0)
        self.assertTrue(np.any(middle != frame))
        self.assertTrue(np.any(middle != background))
        self.assertTrue(np.any(early != background))
        np.testing.assert_array_equal(final, background)

    def test_empty_mask_falls_back_to_the_background(self):
        frame = np.full((60, 80, 3), 90, np.uint8)
        background = np.full_like(frame, 15)
        np.testing.assert_array_equal(
            render_teleport(frame, background, np.zeros((60, 80), np.float32), 0.4),
            background,
        )


class CleanPlateTests(unittest.TestCase):
    def test_rebuild_keeps_sharp_room_colours_instead_of_a_blur(self):
        height, width = 80, 120
        wall = np.zeros((height, width, 3), np.uint8)
        for y in range(height):
            wall[y, :] = (y * 3 % 250, 120, 40)
        person = wall.copy()
        person[20:70, 40:80] = (0, 0, 255)  # rosso: la persona davanti al muro
        mask = np.zeros((height, width), np.float32)
        mask[18:72, 38:82] = 1.0
        plate = app.build_clean_plate(person, mask)
        self.assertLess(int(plate[18:72, 38:82, 2].max()), 60)  # niente rosso
        for y in range(28, 62):
            np.testing.assert_array_equal(plate[y, 50:70], wall[y, 50:70])

    def test_empty_mask_returns_the_frame_untouched(self):
        frame = np.arange(60 * 80 * 3, dtype=np.uint8).reshape(60, 80, 3)
        np.testing.assert_array_equal(
            app.build_clean_plate(frame, np.zeros((60, 80), np.float32)), frame
        )


class GokuVideoLoopTests(unittest.TestCase):
    def test_pose_triggers_the_teleport_on_preview_and_virtual_camera(self):
        frames = [np.full((80, 120, 3), 20 + 4 * index, np.uint8) for index in range(40)]
        capture = Mock()
        capture.read.side_effect = [(True, frame) for frame in frames]
        segmenter, recognizer = Mock(), Mock()
        recognizer.recognize_pose.return_value = True
        virtual = Mock(width=120, height=80)
        preview = []
        ticks = iter(range(400))
        with ExitStack() as mocks:
            mocks.enter_context(patch.object(app, "parse_args", return_value=arguments(mode="goku")))
            mocks.enter_context(patch.object(app, "download_models"))
            mocks.enter_context(patch.object(app, "open_camera", return_value=capture))
            mocks.enter_context(patch.object(app, "create_tasks", return_value=(segmenter, recognizer)))
            sound_factory = mocks.enter_context(
                patch.object(app, "VanishSound", return_value=Mock()))
            mocks.enter_context(patch.object(app, "open_virtual_camera", return_value=virtual))
            mocks.enter_context(patch.object(app, "person_mask", return_value=np.ones((80, 120), np.float32)))
            mocks.enter_context(patch.object(app, "background_person_coverage", return_value=0.0))
            mocks.enter_context(patch.object(app.time, "perf_counter",
                                             side_effect=lambda: next(ticks) * 0.5))
            mocks.enter_context(patch.object(app.cv2, "namedWindow"))
            mocks.enter_context(patch.object(app.cv2, "resizeWindow"))
            mocks.enter_context(patch.object(app.cv2, "destroyAllWindows"))
            mocks.enter_context(patch.object(
                app.cv2, "imshow", side_effect=lambda name, frame: preview.append(frame.copy())))
            keys = chain(repeat(0, 39), [ord("q")])  # quit at the last frame
            mocks.enter_context(patch.object(app.cv2, "waitKey", side_effect=lambda *_: next(keys)))
            mocks.enter_context(patch("builtins.print"))
            self.assertEqual(app.run(), 0)
        recognizer.recognize_pose.assert_called()
        # Goku plays its own Instant Transmission whoosh, not the Naruto MP3.
        self.assertEqual(sound_factory.call_args.args, (app.GOKU_SOUND_PATH,))
        self.assertTrue(any(np.any(shown != frames[index])
                            for index, shown in enumerate(preview)))


if __name__ == "__main__":
    unittest.main()

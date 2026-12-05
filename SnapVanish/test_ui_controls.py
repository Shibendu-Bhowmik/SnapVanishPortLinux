"""Controlli dell'interfaccia: menu degli effetti e comandi nella finestra.

Le finestre OpenCV non vengono aperte: viene sostituito solo il livello di
finestra (namedWindow/imshow/waitKey/mouse), quindi il codice vero dei bottoni
e delle scorciatoie viene eseguito su un display qualsiasi.
"""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from local_app import vanish_cam as app
from test_video_output import arguments


MENU_TITLE = "Scegli effetto"
BUTTONS = (("normal", 130), ("naruto", 245), ("goku", 360))
BUTTON_LEFT, BUTTON_RIGHT, BUTTON_HEIGHT = 65, 635, 94


class MenuHarness:
    """Esegue choose_mode alimentando click e tasti, senza aprire finestre."""

    def __init__(self, steps, visible=1):
        self.steps = list(steps)
        self.visible = visible
        self.click = None
        self.window_titles = []

    def run(self):
        with ExitStack() as mocks:
            mocks.enter_context(patch.object(
                app.cv2, "namedWindow",
                side_effect=lambda title, *rest: self.window_titles.append(title),
            ))
            mocks.enter_context(patch.object(app.cv2, "destroyWindow"))
            mocks.enter_context(patch.object(app.cv2, "imshow"))
            mocks.enter_context(patch.object(app.cv2, "setMouseCallback", side_effect=self._register))
            mocks.enter_context(patch.object(app.cv2, "getWindowProperty", return_value=self.visible))
            mocks.enter_context(patch.object(app.cv2, "waitKey", side_effect=self._next_key))
            return app.choose_mode()

    def _register(self, title, callback):
        self.click = callback

    def _next_key(self, delay=None):
        step = self.steps.pop(0)
        if isinstance(step, tuple):
            x, y, *event = step
            self.click(event[0] if event else app.cv2.EVENT_LBUTTONUP, x, y, 0, None)
            return 0
        return step


class MenuButtonTests(unittest.TestCase):
    def test_each_button_click_selects_its_mode(self):
        for mode, top in BUTTONS:
            with self.subTest(mode=mode):
                self.assertEqual(MenuHarness([(350, top + 47)]).run(), mode)

    def test_button_edges_still_react(self):
        for mode, top in BUTTONS:
            for x, y in (
                (BUTTON_LEFT, top),
                (BUTTON_RIGHT, top + BUTTON_HEIGHT),
                (BUTTON_LEFT, top + BUTTON_HEIGHT),
                (BUTTON_RIGHT, top),
            ):
                with self.subTest(mode=mode, x=x, y=y):
                    self.assertEqual(MenuHarness([(x, y)]).run(), mode)

    def test_click_outside_the_buttons_keeps_the_menu_open(self):
        outside = [(64, 150), (636, 150), (350, 129), (350, 225), (350, 519)]
        self.assertIsNone(MenuHarness(outside + [ord("q")]).run())

    def test_click_in_the_gap_between_buttons_selects_nothing(self):
        harness = MenuHarness([(350, 225), (350, 400)])
        self.assertEqual(harness.run(), "goku")

    def test_right_click_does_not_select(self):
        right = app.cv2.EVENT_RBUTTONUP
        self.assertIsNone(MenuHarness([(350, 150, right), ord("q")]).run())

    def test_menu_window_is_created_and_closed(self):
        harness = MenuHarness([(350, 150)])
        self.assertEqual(harness.run(), "normal")
        self.assertEqual(harness.window_titles, [MENU_TITLE])


class MenuKeyboardTests(unittest.TestCase):
    def test_number_keys_select_modes(self):
        for key, mode in ((ord("1"), "normal"), (ord("2"), "naruto"), (ord("3"), "goku")):
            with self.subTest(key=key):
                self.assertEqual(MenuHarness([key]).run(), mode)

    def test_back_keys_cancel_without_choosing(self):
        for key in (ord("q"), 27):
            with self.subTest(key=key):
                self.assertIsNone(MenuHarness([key]).run())

    def test_other_keys_are_ignored(self):
        self.assertEqual(MenuHarness([ord("x"), ord("4"), ord("0"), ord("2")]).run(), "naruto")
        self.assertIsNone(MenuHarness([ord(" "), ord("z"), ord("q")]).run())

    def test_closing_the_menu_window_cancels(self):
        self.assertIsNone(MenuHarness([0], visible=0).run())


class MenuWiringTests(unittest.TestCase):
    def test_cancelling_the_menu_never_opens_the_camera(self):
        with ExitStack() as mocks:
            mocks.enter_context(patch.object(app, "parse_args", return_value=arguments(mode=None)))
            mocks.enter_context(patch.object(app, "choose_mode", return_value=None))
            camera = mocks.enter_context(patch.object(app, "run_camera"))
            self.assertEqual(app.run(), 0)
        camera.assert_not_called()

    def test_chosen_mode_reaches_the_camera_loop(self):
        for mode in ("normal", "naruto", "goku"):
            with self.subTest(mode=mode), ExitStack() as mocks:
                mocks.enter_context(patch.object(app, "parse_args", return_value=arguments(mode=None)))
                mocks.enter_context(patch.object(app, "choose_mode", return_value=mode))
                camera = mocks.enter_context(patch.object(app, "run_camera", return_value=0))
                self.assertEqual(app.run(), 0)
                self.assertEqual(camera.call_args.args[2], mode)

    def test_mode_flag_skips_the_menu(self):
        with ExitStack() as mocks:
            mocks.enter_context(patch.object(app, "parse_args", return_value=arguments(mode="goku")))
            menu = mocks.enter_context(patch.object(app, "choose_mode"))
            camera = mocks.enter_context(patch.object(app, "run_camera", return_value=0))
            self.assertEqual(app.run(), 0)
        menu.assert_not_called()
        self.assertEqual(camera.call_args.args[2], "goku")


def run_camera_loop(keys, frames, mode="normal", vanish_seconds=1e-6, constants=None):
    """Esegue run_camera con una webcam finta e tasti programmati."""
    capture = Mock()
    capture.read.side_effect = [
        (True, np.full((80, 120, 3), value, np.uint8)) for value in frames
    ]
    segmenter, recognizer = Mock(), Mock()
    recognizer.recognize_pose.return_value = False
    recognizer.recognize_joined_hands.return_value = False
    preview = []
    with ExitStack() as mocks:
        mocks.enter_context(patch.object(app, "parse_args", return_value=arguments(mode=mode)))
        mocks.enter_context(patch.object(app, "download_models"))
        mocks.enter_context(patch.object(app, "open_camera", return_value=capture))
        mocks.enter_context(patch.object(app, "create_tasks", return_value=(segmenter, recognizer)))
        mocks.enter_context(patch.object(app, "recognize_gesture", return_value=("None", 0.0)))
        mocks.enter_context(patch.object(app, "load_log", return_value=np.zeros((10, 10, 4), np.uint8)))
        mocks.enter_context(patch.object(app, "open_virtual_camera", return_value=None))
        mocks.enter_context(patch.object(app, "person_mask", return_value=np.ones((80, 120), np.float32)))
        mocks.enter_context(patch.object(app, "background_has_person", return_value=False))
        mocks.enter_context(patch.object(app, "CALIBRATION_SECONDS", 0.0))
        mocks.enter_context(patch.object(app, "BACKGROUND_SAMPLE_SECONDS", 0.0))
        mocks.enter_context(patch.object(app, "VANISH_SECONDS", vanish_seconds))
        for name, value in (constants or {}).items():
            mocks.enter_context(patch.object(app, name, value))
        fullscreen = mocks.enter_context(patch.object(app, "set_fullscreen"))
        mocks.enter_context(patch.object(app.cv2, "namedWindow"))
        mocks.enter_context(patch.object(app.cv2, "resizeWindow"))
        mocks.enter_context(patch.object(app.cv2, "destroyAllWindows"))
        mocks.enter_context(patch.object(
            app.cv2, "imshow", side_effect=lambda name, frame: preview.append(frame.copy())
        ))
        mocks.enter_context(patch.object(app.cv2, "waitKey", side_effect=keys))
        sound = mocks.enter_context(patch.object(app, "VanishSound")).return_value
        printed = mocks.enter_context(patch("builtins.print"))
        result = app.run()
    return SimpleNamespace(
        result=result, preview=preview, fullscreen=fullscreen, sound=sound, printed=printed
    )


class CameraWindowKeyTests(unittest.TestCase):
    def test_q_and_escape_close_the_window(self):
        for key in (ord("q"), 27):
            with self.subTest(key=key):
                loop = run_camera_loop([key], [50])
                self.assertEqual(loop.result, 0)
                self.assertEqual(len(loop.preview), 1)

    def test_space_takes_a_new_background_plate(self):
        loop = run_camera_loop([0, ord(" "), ord("q")], [50, 200, 200])
        messages = [
            call.args[0] for call in loop.printed.call_args_list
            if call.args and isinstance(call.args[0], str)
        ]
        plate_requests = [m for m in messages if "Esci dall'inquadratura per 4 secondi" in m]
        self.assertEqual(len(plate_requests), 2)
        self.assertEqual(loop.preview[-1].reshape(-1, 3).mean(), 200)

    def test_v_vanishes_and_r_brings_the_live_feed_back(self):
        loop = run_camera_loop([ord("v"), 0, ord("r"), ord("q")], [50, 200, 200, 200])
        self.assertEqual(loop.preview[1].reshape(-1, 3).mean(), 50)  # stanza vuota
        self.assertEqual(loop.preview[-1].reshape(-1, 3).mean(), 200)  # feed dal vivo
        self.assertEqual(loop.result, 0)

    def test_f_toggles_fullscreen_both_ways(self):
        loop = run_camera_loop([ord("f"), ord("f"), ord("q")], [50, 50, 50])
        self.assertEqual([c.args[0] for c in loop.fullscreen.call_args_list], [True, False])

    def test_v_plays_the_goku_teleport_sound(self):
        loop = run_camera_loop([ord("v"), ord("q")], [50, 200], mode="goku")
        loop.sound.play.assert_called_once()

    def test_v_plays_the_naruto_sound(self):
        loop = run_camera_loop([ord("v"), ord("q")], [50, 200], mode="naruto")
        loop.sound.play.assert_called_once()


if __name__ == "__main__":
    unittest.main()

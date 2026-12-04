"""Alias the top-level vanish_cam module (same module object, same state)."""

import sys

import vanish_cam

sys.modules[__name__] = vanish_cam

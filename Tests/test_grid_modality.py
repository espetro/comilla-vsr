"""GRID modality integrity tests. Stdlib only."""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "ops" / "vsr_train" / "grid_modality.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("comilla_grid_modality", MODULE_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gm = _load_module()


def video(value: int = 100, frames: int = 75) -> list[list[list[int]]]:
    return [[[value, value], [value, value]] for _ in range(frames)]


def words(frames: int = 75) -> list[tuple[str, int, int]]:
    return [(f"w{i}", 5 + i * 10, 14 + i * 10) for i in range(6)]


def tone(samples: int = 48000, amplitude: int = 5000) -> list[int]:
    return [int(amplitude * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(samples)]


class AudioMeasurementTests(unittest.TestCase):
    def test_tone_is_audio_ok(self):
        metrics = gm.measure_audio(tone())
        self.assertGreater(metrics["rms_dbfs"], -20.0)
        self.assertGreater(metrics["active_fraction"], 0.5)
        self.assertEqual(metrics["clipping_fraction"], 0.0)

    def test_silence_is_not_audio_ok(self):
        result = gm.measure_clip(video(), [0] * 48000, 75, words(), 48000)
        self.assertFalse(result["audio_ok"])
        self.assertTrue(result["video_ok"])
        self.assertEqual(result["source_modality"], "video-only")
        self.assertEqual(result["views"], ["video"])

    def test_sample_count_excludes_zero_padding(self):
        samples = tone(24000) + [0] * 24000
        padded = gm.measure_audio(samples, 48000)
        unpadded = gm.measure_audio(samples, 24000)
        self.assertGreater(padded["active_fraction"], 0.2)
        self.assertLess(padded["active_fraction"], 0.6)
        self.assertGreater(unpadded["active_fraction"], 0.8)

    def test_empty_audio_has_finite_json_levels(self):
        metrics = gm.measure_audio([], 0)
        self.assertTrue(math.isfinite(metrics["rms_dbfs"]))
        self.assertTrue(math.isfinite(metrics["peak_dbfs"]))


class ClipMeasurementTests(unittest.TestCase):
    def test_intact_clip_is_audiovisual_and_expands_to_three_views(self):
        result = gm.measure_clip(video(), tone(), 75, words(), 48000)
        self.assertEqual(result["source_modality"], "audiovisual")
        self.assertEqual(result["views"], ["video", "audio", "audiovisual"])
        self.assertTrue(result["video_ok"])
        self.assertTrue(result["audio_ok"])
        self.assertTrue(result["alignment"]["inside_clip"])

    def test_blank_video_is_not_video_ok(self):
        result = gm.measure_clip(video(0), tone(), 75, words(), 48000)
        self.assertFalse(result["video_ok"])
        self.assertEqual(result["source_modality"], "audio-only")
        self.assertEqual(result["views"], ["audio"])

    def test_short_video_is_rejected_before_audio_is_considered(self):
        result = gm.measure_clip(video()[:60], tone(), 60, words(60), 48000)
        self.assertFalse(result["video_ok"])
        self.assertEqual(result["source_modality"], "audio-only")

    def test_alignment_outside_the_clip_rejects_video(self):
        bad_words = words()
        bad_words[-1] = ("w5", 70, 90)
        result = gm.measure_clip(video(), tone(), 75, bad_words, 48000)
        self.assertFalse(result["alignment"]["inside_clip"])
        self.assertFalse(result["video_ok"])


class ViewManifestTests(unittest.TestCase):
    def test_views_reference_the_source_row_and_role(self):
        modality = gm.measure_clip(video(), tone(), 75, words(), 48000)
        row = {
            "id": "s3_bbaf1a",
            "speaker": 3,
            "split": "train",
            "row": 7,
            "frames": 75,
            "words": words(),
            "modality": modality,
        }
        views = gm.view_rows([row])
        self.assertEqual([len(views[name]) for name in ("video", "audio", "audiovisual")], [1, 1, 1])
        self.assertEqual(views["video"][0]["role"], "recognizer_input")
        self.assertEqual(views["audio"][0]["role"], "teacher_or_control")
        self.assertEqual(views["audiovisual"][0]["role"], "research_pair")
        self.assertEqual(views["video"][0]["source_row"], 7)
        self.assertEqual(views["video"][0]["text"], "w0 w1 w2 w3 w4 w5")


if __name__ == "__main__":
    unittest.main()

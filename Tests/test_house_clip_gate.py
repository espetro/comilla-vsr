"""Fixtures for the House clip-level CREC alignment gate."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gate = _load("comilla_house_clip_gate", ROOT / "tools" / "vsr_data" / "house_clip_gate.py")


class WordTimestampTests(unittest.TestCase):
    def test_parse_word_timestamps_ignores_segment_lines(self):
        output = """
segments: 1
  [   0.16 ->   14.88] Of nearly six thousand students.
words: 2
  [   0.16 ->    0.40] Of
  [   0.40 ->    0.72] nearly
"""
        rows = gate.parse_word_timestamps(output)
        self.assertEqual([row["word"] for row in rows], ["of", "nearly"])
        self.assertAlmostEqual(rows[0]["start"], 0.16)
        self.assertAlmostEqual(rows[1]["end"], 0.72)


class CandidateSpanTests(unittest.TestCase):
    def test_contiguous_cues_group_into_clip_length_spans(self):
        cues = [
            {"start": 100.0, "end": 102.0, "text": "alpha beta"},
            {"start": 102.0, "end": 104.0, "text": "gamma delta"},
            {"start": 104.0, "end": 106.5, "text": "epsilon zeta"},
            {"start": 109.0, "end": 110.0, "text": "too short"},
        ]
        spans = gate.candidate_spans(cues, 0.0, 100.0, 20.0, min_s=5.0, max_s=8.0, gap_s=1.0)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0]["start"], 0.0)
        self.assertAlmostEqual(spans[0]["end"], 6.5)
        self.assertEqual(spans[0]["words"], ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"])

    def test_max_duration_splits_continuous_captioning(self):
        cues = [
            {"start": float(i), "end": float(i + 1), "text": f"w{i}"}
            for i in range(12)
        ]
        spans = gate.candidate_spans(cues, 0.0, 0.0, 20.0, min_s=4.0, max_s=6.0, gap_s=1.0)
        self.assertEqual(len(spans), 2)
        self.assertLessEqual(spans[0]["duration"], 6.0)


class LocationTests(unittest.TestCase):
    def test_locate_query_finds_the_embedded_text(self):
        query = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        target = ["filler"] * 20 + query + ["filler"] * 20
        result = gate.locate_query(query, target, gate.ngram_positions(target, 3), n=3, context_words=10)
        self.assertTrue(result["found"])
        self.assertEqual(result["target_start"], 20)
        self.assertEqual(result["target_end"], 26)
        self.assertEqual(result["query_coverage"], 1.0)
        self.assertEqual(result["vote_ratio"], 0.0)

    def test_locate_query_reports_no_anchor_for_absent_text(self):
        query = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        target = ["filler"] * 30
        result = gate.locate_query(query, target, gate.ngram_positions(target, 3), n=3)
        self.assertFalse(result["found"])
        self.assertEqual(result["reason"], "no unique n-gram anchor")

    def test_direct_coverage_is_symmetric(self):
        score = gate.direct_coverage(["a", "b", "c", "d"], ["x", "a", "b", "c", "d"])
        self.assertEqual(score["left"], 1.0)
        self.assertEqual(score["right"], 0.8)
        self.assertAlmostEqual(score["mean"], 0.9)


class TemporalGateTests(unittest.TestCase):
    def test_systematic_caption_lag_is_removed_before_the_local_error_gate(self):
        rows = [
            {"midpoint_error_s": -1.00, "abs_duration_error_s": 0.2, "reasons": [], "accepted": True},
            {"midpoint_error_s": -0.90, "abs_duration_error_s": 0.2, "reasons": [], "accepted": True},
            {"midpoint_error_s": -4.00, "abs_duration_error_s": 0.2, "reasons": [], "accepted": True},
        ]
        bias = gate.apply_temporal_gate(rows, max_midpoint_residual_s=1.0, max_duration_error_s=2.5)
        self.assertAlmostEqual(bias, -1.0)
        self.assertTrue(rows[0]["accepted"])
        self.assertTrue(rows[1]["accepted"])
        self.assertFalse(rows[2]["accepted"])
        self.assertIn("midpoint-error-high", rows[2]["reasons"])
        self.assertAlmostEqual(rows[0]["abs_midpoint_residual_s"], 0.0)

    def test_duration_outlier_is_rejected(self):
        rows = [
            {"midpoint_error_s": -1.0, "abs_duration_error_s": 0.2, "reasons": [], "accepted": True},
            {"midpoint_error_s": -1.0, "abs_duration_error_s": 4.0, "reasons": [], "accepted": True},
        ]
        gate.apply_temporal_gate(rows, max_midpoint_residual_s=1.0, max_duration_error_s=2.5)
        self.assertTrue(rows[0]["accepted"])
        self.assertFalse(rows[1]["accepted"])
        self.assertIn("duration-error-high", rows[1]["reasons"])


if __name__ == "__main__":
    unittest.main()

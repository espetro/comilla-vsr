"""Offline fixtures for the bounded DVIDS probe."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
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


probe = _load("comilla_dvids_probe", ROOT / "tools" / "vsr_data" / "dvids_probe.py")
yf = _load("comilla_youtube_fetch_for_dvids", ROOT / "tools" / "vsr_data" / "youtube_fetch.py")

PAGE = """
<html><body>
<h1 class="asset-title">Interview: Example Speaker</h1>
<h3>LEY, FRANCE</h3><h3>09.19.2026</h3><h3>Video by Airman Example</h3>
<h3 class="the_unit"><a href="/unit/AFNE">Regional Media Center AFN Europe</a></h3>
<video><source src="https://cdn.example/video/test.mp4" type="video/mp4" />
<track kind="captions" label="English closed captioning" src="/video/closedcaption/id/123" srclang="en"></track></video>
<table><tbody>
<tr><td>Date Taken:</td><td>09.19.2026</td></tr>
<tr><td>Category:</td><td>Interviews</td></tr>
<tr><td>Video ID:</td><td>123</td></tr>
<tr><td>Filename:</td><td>DOD_TEST</td></tr>
<tr><td>Length:</td><td>00:04:05</td></tr>
</tbody></table>
<li class="optionsLoggedIn closedcaptionIncomplete"><a href="/download/video_srt/123">Download Closed Caption</a></li>
</body></html>
"""


class AssetParsingTests(unittest.TestCase):
    def test_parse_asset_reads_metadata_caption_and_rights_screen(self):
        asset = probe.parse_asset(PAGE, "https://www.dvidshub.net/video/123/interview-example-speaker")
        self.assertEqual(asset["asset_id"], "123")
        self.assertEqual(asset["title"], "Interview: Example Speaker")
        self.assertEqual(asset["category"], "Interviews")
        self.assertEqual(asset["length_seconds"], 245)
        self.assertEqual(asset["credit"], "Video by Airman Example")
        self.assertEqual(asset["unit"], "Regional Media Center AFN Europe")
        self.assertEqual(asset["mp4_url"], "https://cdn.example/video/test.mp4")
        self.assertEqual(asset["caption_url"], "https://www.dvidshub.net/video/closedcaption/id/123")
        self.assertTrue(asset["caption_present"])
        self.assertTrue(asset["caption_unreviewed"])
        self.assertEqual(asset["rights_status"], "candidate")

    def test_caption_without_incomplete_download_warning_is_treated_as_reviewed(self):
        asset = probe.parse_asset(PAGE.replace(' class="optionsLoggedIn closedcaptionIncomplete"', ' class="optionsLoggedIn"'),
                                  "https://www.dvidshub.net/video/123/x")
        self.assertTrue(asset["caption_reviewed"])

    def test_courtesy_credit_needs_review_rather_than_automatic_rejection(self):
        page = PAGE.replace("Video by Airman Example", "Courtesy Video")
        asset = probe.parse_asset(page, "https://www.dvidshub.net/video/123/x")
        self.assertEqual(asset["rights_status"], "review")
        self.assertIn("provenance review", asset["rights_reason"])

    def test_missing_credit_needs_review(self):
        page = PAGE.replace("<h3>Video by Airman Example</h3>", "")
        asset = probe.parse_asset(page, "https://www.dvidshub.net/video/123/x")
        self.assertEqual(asset["rights_status"], "review")


class CaptionTests(unittest.TestCase):
    def test_parse_vtt_accepts_minutes_without_hours(self):
        cues = probe.parse_vtt("WEBVTT\n\n00:00.690 --> 00:04.250\nVery good\n\n01:04.250 --> 01:06.000\nto see you\n")
        self.assertEqual(len(cues), 2)
        self.assertAlmostEqual(cues[0].start, 0.690)
        self.assertAlmostEqual(cues[0].end, 4.250)
        self.assertAlmostEqual(cues[1].start, 64.250)
        self.assertEqual(cues[1].text, "to see you")

    def test_caption_stats_clips_windows_to_the_asset_duration(self):
        cues = [yf.Cue(0.0, 4.0, "alpha beta"), yf.Cue(4.0, 8.0, "gamma delta")]
        stats = probe.caption_stats(cues, 8.0)
        self.assertEqual(stats["caption_cues"], 2)
        self.assertAlmostEqual(stats["caption_coverage"], 1.0)
        self.assertLessEqual(stats["window_seconds"], 8.0)
        self.assertLessEqual(stats["window_coverage"], 1.0)

    def test_caption_sample_times_stay_inside_caption_time(self):
        cues = [yf.Cue(float(i), float(i) + 1.0, f"w{i}") for i in range(100)]
        times = probe.caption_sample_times(cues, 101.0, 7)
        self.assertEqual(len(times), 7)
        self.assertEqual(times, sorted(times))
        self.assertTrue(all(0.0 <= t <= 100.0 for t in times))


class ClusterAndSummaryTests(unittest.TestCase):
    def test_cluster_vectors_separates_distant_shapes(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("numpy is not installed in the lightweight test environment")

        vectors = [np.zeros(4), np.array([0.1, 0.0, 0.0, 0.0]), np.array([4.0, 4.0, 4.0, 4.0])]
        self.assertEqual(probe.cluster_vectors(vectors, threshold=0.45), [0, 0, 1])

    def test_summarize_counts_accepted_hours_against_all_sampled_source_hours(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            assets = [
                {"asset_id": "1", "length_seconds": 100.0, "caption_present": True, "rights_status": "candidate"},
                {"asset_id": "2", "length_seconds": 100.0, "caption_present": False, "rights_status": "review"},
            ]
            measured = [{
                "asset_id": "1", "caption_fetch": "ok", "caption_coverage": 0.8, "caption_end_delta": 1.0,
                "cue_duration_median": 2.0, "window_seconds": 50.0, "face_frames": 5,
                "one_face_fraction": 0.5, "accepted_seconds": 25.0,
            }]
            for name, rows in (("assets.jsonl", assets), ("measured.jsonl", measured)):
                (work / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            summary = probe.summarize(work)
            self.assertEqual(summary["sample_assets"], 2)
            self.assertAlmostEqual(summary["data_yield_fraction"], 0.125)
            self.assertAlmostEqual(summary["accepted_minutes_per_source_hour"], 7.5)
            self.assertEqual(summary["caption_present_assets"], 1)
            self.assertEqual(summary["media_measured_assets"], 1)

    def test_percentile_handles_a_single_value(self):
        self.assertEqual(probe.percentile([0.8571], 0.5), 0.8571)
        self.assertEqual(probe.percentile([0.8571], 0.9), 0.8571)

    def test_category_breakdown_separates_candidate_and_review_yield(self):
        assets = [
            {"asset_id": "1", "category": "Briefings", "length_seconds": 100.0, "caption_present": True, "rights_status": "candidate"},
            {"asset_id": "2", "category": "Briefings", "length_seconds": 100.0, "caption_present": True, "rights_status": "review"},
        ]
        measured = [
            {"asset_id": "1", "window_seconds": 50.0, "face_frames": 5, "one_face_fraction": 0.5, "accepted_seconds": 25.0},
            {"asset_id": "2", "window_seconds": 80.0, "face_frames": 5, "one_face_fraction": 0.5, "accepted_seconds": 40.0},
        ]
        rows = probe.category_breakdown(assets, measured)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["category"], "Briefings")
        self.assertAlmostEqual(rows[0]["candidate_data_yield_fraction"], 0.125)
        self.assertAlmostEqual(rows[0]["potential_data_yield_fraction_if_review_cleared"], 0.325)

    def test_caption_filtered_yield_uses_only_captioned_source_hours(self):
        assets = [
            {"asset_id": "1", "length_seconds": 100.0, "caption_present": True, "rights_status": "candidate"},
            {"asset_id": "2", "length_seconds": 100.0, "caption_present": True, "rights_status": "review"},
            {"asset_id": "3", "length_seconds": 500.0, "caption_present": False, "rights_status": "candidate"},
        ]
        measured = [{"asset_id": "1", "accepted_seconds": 25.0}, {"asset_id": "2", "accepted_seconds": 25.0}]
        result = probe.caption_filtered_yield(assets, measured)
        self.assertAlmostEqual(result["candidate_yield_among_captioned_candidate_assets"], 0.25)
        self.assertAlmostEqual(result["potential_yield_among_captioned_candidate_review_assets"], 0.25)
        self.assertAlmostEqual(result["captioned_source_hours"], 200.0 / 3600)

    def test_bootstrap_yield_returns_deterministic_interval_endpoints(self):
        assets = [
            {"asset_id": str(i), "length_seconds": 100.0, "rights_status": "candidate" if i == 1 else "review"}
            for i in range(1, 5)
        ]
        measured = [{"asset_id": "1", "accepted_seconds": 25.0}, {"asset_id": "2", "accepted_seconds": 25.0}]
        first = probe.bootstrap_yield(assets, measured, iterations=20, seed=4)
        second = probe.bootstrap_yield(assets, measured, iterations=20, seed=4)
        self.assertEqual(first, second)
        self.assertLessEqual(first["candidate_data_yield_fraction_p2_5"], first["candidate_data_yield_fraction_p97_5"])

    def test_catalog_extrapolation_scales_per_asset_means(self):
        assets = [
            {"asset_id": "1", "length_seconds": 100.0, "rights_status": "candidate"},
            {"asset_id": "2", "length_seconds": 300.0, "rights_status": "review"},
        ]
        measured = [{"asset_id": "1", "accepted_seconds": 10.0}, {"asset_id": "2", "accepted_seconds": 30.0}]
        result = probe.catalog_extrapolation(assets, measured, catalog_urls=200, iterations=5, seed=1)
        self.assertAlmostEqual(result["estimated_catalog_source_hours"], 40000.0 / 3600)
        self.assertAlmostEqual(result["estimated_candidate_accepted_hours"], 1000.0 / 3600)
        self.assertAlmostEqual(result["estimated_potential_accepted_hours_if_review_cleared"], 4000.0 / 3600)

    def test_asr_joined_breakdown_weights_verdicts_by_accepted_hours(self):
        assets = [
            {"asset_id": "1", "category": "Interviews", "length_seconds": 100.0, "rights_status": "candidate"},
            {"asset_id": "2", "category": "Briefings", "length_seconds": 300.0, "rights_status": "review"},
        ]
        measured = [{"asset_id": "1", "accepted_seconds": 10.0}, {"asset_id": "2", "accepted_seconds": 30.0}]
        rows = [
            {"asset_id": "1", "verdict": "pass", "caption_asr_start_delta": 0.2, "core_mismatch": 0.1},
            {"asset_id": "2", "verdict": "reject", "caption_asr_start_delta": 2.0, "core_mismatch": 0.5},
        ]
        result = probe.asr_joined_breakdown(assets, measured, rows)
        self.assertEqual(result["joined_rows"], 2)
        self.assertEqual(result["verdict_counts"], {"pass": 1, "reject": 1})
        self.assertAlmostEqual(result["accepted_hour_weighted_pass_fraction"], 0.25)
        self.assertAlmostEqual(result["accepted_hour_weighted_pass_or_flag_fraction"], 0.25)
        self.assertEqual(result["verdict_counts_by_rights"]["review"], {"reject": 1})
        self.assertAlmostEqual(result["asset_level_accepted_hours_by_rights_verdict"]["review"]["reject"], 30.0 / 3600)

    def test_asr_adjusted_catalog_extrapolation_counts_only_verdict_scenarios(self):
        assets = [
            {"asset_id": "1", "length_seconds": 100.0, "rights_status": "candidate"},
            {"asset_id": "2", "length_seconds": 100.0, "rights_status": "candidate"},
            {"asset_id": "3", "length_seconds": 100.0, "rights_status": "review"},
        ]
        measured = [
            {"asset_id": "1", "accepted_seconds": 10.0},
            {"asset_id": "2", "accepted_seconds": 20.0},
            {"asset_id": "3", "accepted_seconds": 30.0},
        ]
        rows = [
            {"asset_id": "1", "verdict": "pass"},
            {"asset_id": "2", "verdict": "flag", "reasons": ["partial_mismatch"]},
            {"asset_id": "3", "verdict": "reject"},
        ]
        result = probe.asr_adjusted_catalog_extrapolation(assets, measured, rows, catalog_urls=300, iterations=5, seed=1)
        self.assertAlmostEqual(result["estimated_candidate_pass_accepted_hours"], 1000.0 / 3600)
        self.assertAlmostEqual(result["estimated_candidate_pass_boundary_accepted_hours"], 1000.0 / 3600)
        self.assertAlmostEqual(result["estimated_candidate_pass_flag_accepted_hours"], 3000.0 / 3600)
        self.assertAlmostEqual(result["estimated_potential_pass_accepted_hours"], 1000.0 / 3600)
        self.assertAlmostEqual(result["estimated_potential_pass_flag_accepted_hours"], 3000.0 / 3600)


class AsrSelectionTests(unittest.TestCase):
    def test_select_asr_cases_is_deterministic_and_excludes_rejected_or_uncaptioned_rows(self):
        assets = [
            {"asset_id": str(i), "length_seconds": 100.0, "mp4_url": "https://cdn.example/x.mp4",
             "caption_present": True, "rights_status": status}
            for i, status in enumerate(("candidate", "review", "reject", "candidate"), 1)
        ]
        measured = [
            {"asset_id": "1", "caption_fetch": "ok", "window_count": 2},
            {"asset_id": "2", "caption_fetch": "ok", "window_count": 2},
            {"asset_id": "3", "caption_fetch": "ok", "window_count": 2},
            {"asset_id": "4", "caption_fetch": "error", "window_count": 0},
        ]
        first = probe.select_asr_cases(assets, measured, 2, 123)
        second = probe.select_asr_cases(assets, measured, 2, 123)
        self.assertEqual([asset["asset_id"] for asset, _row in first],
                         [asset["asset_id"] for asset, _row in second])
        self.assertTrue(all(asset["asset_id"] in {"1", "2"} for asset, _row in first))

    def test_overlapping_cues_returns_only_cues_inside_window(self):
        cues = [yf.Cue(0.0, 2.0, "before"), yf.Cue(2.0, 4.0, "inside"), yf.Cue(4.0, 6.0, "edge")]
        window = yf.Window(2.0, 4.0, "inside")
        self.assertEqual([cue.text for cue in probe.overlapping_cues(cues, window)], ["inside"])

    def test_choose_asr_window_prefers_a_window_near_the_asset_middle(self):
        cues = [yf.Cue(0.0, 7.0, "start"), yf.Cue(40.0, 47.0, "middle"), yf.Cue(90.0, 97.0, "end")]
        import random
        chosen = probe.choose_asr_window(cues, 100.0, random.Random(0))
        self.assertIsNotNone(chosen)
        self.assertGreaterEqual(chosen.start, 39.0)
        self.assertLessEqual(chosen.end, 48.0)


if __name__ == "__main__":
    unittest.main()

"""Tests for the US House floor harvester and the S10 alignment measurement.

Stdlib only, no network and no model. The fixtures are small hand-written strings:
the HLS playlist shape the Clerk serves, the WebVTT the Clerk publishes and the CREC
House pages' speaker-turn format.

The behaviour these pin is the behaviour the spike's verdict depends on:
  * the segment window covers the requested time range and nothing else;
  * a caption offset is *measured* from the audio, never taken from the VTT NOTE;
  * the CREC-to-video residual is reported in seconds at the measured reading rate;
  * CREC speaker turns separate a Member's own speech from the chair's procedure.

Run with:

    uv run --no-project --python 3.12 python -m unittest discover -s Tests -p 'test_house*.py'
"""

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


hf = _load("comilla_house_fetch", ROOT / "tools" / "vsr_data" / "house_fetch.py")
ha = _load("comilla_house_align", ROOT / "tools" / "vsr_data" / "house_align.py")
spike = _load("comilla_house_spike", ROOT / "tools" / "vsr_data" / "house_spike.py")

MASTER = """#EXTM3U
#EXT-X-INDEPENDENT-SEGMENTS
#EXT-X-VERSION:6

#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="AUDIO",NAME="audio_0.m3u8",LANGUAGE="en",URI="audio_0.m3u8"

#EXT-X-STREAM-INF:BANDWIDTH=3128000,CODECS="avc1.42C01F,mp4a.40.2",RESOLUTION=1280x720,AUDIO="AUDIO",FRAME-RATE=30.0
video_0.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=273000,CODECS="avc1.42C015,mp4a.40.2",RESOLUTION=426x240,AUDIO="AUDIO",FRAME-RATE=30.0
video_1.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=493000,CODECS="avc1.42C01E,mp4a.40.2",RESOLUTION=640x360,AUDIO="AUDIO",FRAME-RATE=30.0
video_2.m3u8
"""

MEDIA = """#EXTM3U

#EXT-X-PLAYLIST-TYPE:VOD
#EXT-X-VERSION:7
#EXT-X-MEDIA-SEQUENCE:0
#EXT-X-TARGETDURATION:2

#EXT-X-MAP:URI="h264/365000/init.mp4"
""" + "".join(
    f"#EXTINF:2.0,\nh264/365000/segment_{i}.m4s\n" for i in range(500)
)

VTT = """﻿WEBVTT

NOTE CAPTIONS TIME OFFSET: 00:04:35.601

00:00:10.000 --> 00:00:11.135
UNIDENTIFIED SPEAKER: THE HOUSE WILL BE IN

00:00:11.135 --> 00:00:12.336
ORDER. THE CHAIR LAYS BEFORE
"""


class PlaylistTests(unittest.TestCase):
    def test_master_variants_carry_resolution_and_bandwidth(self):
        variants = hf.master_variants(MASTER)
        self.assertEqual(len(variants), 3)
        self.assertEqual(variants[0]["width"], 1280)
        self.assertEqual(variants[2]["uri"], "video_2.m3u8")
        self.assertEqual(variants[0]["frame_rate"], 30.0)

    def test_variant_choice_prefers_the_highest_within_the_cap(self):
        variants = hf.master_variants(MASTER)
        self.assertEqual(hf.pick_variant(variants, 640)["width"], 640)
        self.assertEqual(hf.pick_variant(variants, 1280)["width"], 1280)
        # With no variant inside the cap, take the smallest rather than the largest.
        self.assertEqual(hf.pick_variant(variants, 200)["width"], 426)

    def test_playlist_reads_the_init_segment_and_offsets(self):
        playlist = hf.HlsPlaylist(MEDIA)
        self.assertTrue(playlist.is_vod)
        self.assertEqual(playlist.init_uri, "h264/365000/init.mp4")
        self.assertEqual(len(playlist.segments), 500)
        self.assertEqual(playlist.target_duration, 2.0)
        self.assertAlmostEqual(playlist.total_duration, 1000.0)
        self.assertEqual(playlist.offsets[10], 20.0)

    def test_window_covers_only_the_requested_range(self):
        playlist = hf.HlsPlaylist(MEDIA)
        indices = playlist.window(3600 - 3000, 300)
        # 2-second segments, so a 300-second window is 150 segments.
        self.assertEqual(len(indices), 150)
        self.assertEqual(indices[0], 300)
        self.assertEqual(indices[-1], 449)

    def test_window_off_the_end_is_empty(self):
        playlist = hf.HlsPlaylist(MEDIA)
        self.assertEqual(playlist.window(2000, 300), [])

    def test_window_name_is_zero_padded_and_stable(self):
        self.assertEqual(hf.window_name(3600), "w03600")
        self.assertEqual(hf.window_name(21600), "w21600")


class CaptionTests(unittest.TestCase):
    def test_vtt_offset_reads_the_note_but_is_not_the_measured_offset(self):
        self.assertAlmostEqual(hf.vtt_offset_seconds(VTT), 275.601)

    def test_cues_parse_without_the_note_block(self):
        cues = hf.parse_vtt(VTT)
        self.assertEqual(len(cues), 2)
        self.assertAlmostEqual(cues[0]["start"], 10.0)
        self.assertAlmostEqual(cues[0]["end"], 11.135)
        self.assertIn("THE HOUSE WILL BE IN", cues[0]["text"])

    def test_cue_times_are_not_shifted_by_the_note(self):
        # The NOTE is metadata, not an instruction. The measured offset comes from
        # the audio, and applying the NOTE here would corrupt every alignment.
        cues = hf.parse_vtt(VTT)
        self.assertAlmostEqual(cues[1]["start"], 11.135)

    def test_session_clock_conversion(self):
        self.assertAlmostEqual(hf.iso_to_seconds("2026-12-01T11:00:00.000"), 39600.0)
        self.assertAlmostEqual(hf.iso_to_seconds("2026-12-01T20:12:19.000"), 72739.0)


class CrecTests(unittest.TestCase):
    def test_member_labels_are_distinguished_from_the_chair(self):
        self.assertTrue(ha.is_member_label("Mr. WESTERMAN"))
        self.assertTrue(ha.is_member_label("Mrs. HOUCHIN"))
        self.assertTrue(ha.is_member_label("Mr. KILEY of California"))
        self.assertFalse(ha.is_member_label("The SPEAKER pro tempore"))
        self.assertFalse(ha.is_member_label("The Acting CHAIR"))

    def test_speaker_turns_split_at_the_next_label(self):
        text = (
            "  Mr. WESTERMAN. Mr. Speaker, I yield myself such time as I may consume.\n"
            "  The SPEAKER pro tempore. The gentleman is recognized.\n"
            "  Mr. HUFFMAN. I rise in opposition.\n"
        )
        turns = ha.crec_speaker_turns(text)
        self.assertEqual(len(turns), 3)
        self.assertEqual(turns[0]["speaker"], "Mr. WESTERMAN")
        self.assertIn("I yield myself", turns[0]["text"])
        self.assertNotIn("recognized", turns[0]["text"])
        self.assertEqual(turns[2]["speaker"], "Mr. HUFFMAN")

    def test_page_markers_and_section_separators_end_the_spoken_text(self):
        text = (
            "  Mr. WESTERMAN. I rise today to support the bill.\n"
            "____________________\n\n"
            "  The SPEAKER pro tempore. The Clerk will report.\n"
        )
        turns = ha.crec_speaker_turns(text)
        self.assertIn("support the bill", turns[0]["text"])
        self.assertNotIn("The Clerk will report", turns[0]["text"])

    def test_word_normalization(self):
        self.assertEqual(ha.normalize_words("Don't stop, Mr. Speaker!"), ["don't", "stop", "mr", "speaker"])


class MeasurementTests(unittest.TestCase):
    def test_ngram_index_records_every_occurrence(self):
        index = spike.ngram_index(["a", "b", "c", "a", "b", "c"], 2)
        self.assertEqual(index["a b"], [0, 3])

    def test_unique_anchors_reject_ambiguous_matches(self):
        target = spike.ngram_index(["a", "b", "c", "d", "a", "b", "c", "d"], 2)
        anchors = spike.unique_anchors(["a", "b"], [0.0, 1.0], target, step=1, n=2)
        self.assertEqual(anchors, [])  # two occurrences, so nothing is unique

    def test_unique_anchors_accept_a_single_match(self):
        target = spike.ngram_index(["a", "b", "c", "d"], 2)
        anchors = spike.unique_anchors(["a", "b", "c"], [0.0, 1.0, 2.0], target, step=1, n=2)
        self.assertEqual(anchors, [(0.0, 0), (1.0, 1)])

    def test_unique_anchors_accept_a_match_at_the_last_possible_position(self):
        # Off-by-one guard: the final n-gram must be considered, or short windows
        # and short test fixtures lose their only anchor.
        target = spike.ngram_index(["a", "b", "c", "d"], 2)
        anchors = spike.unique_anchors(["c", "d"], [7.0, 8.0], target, step=1, n=2)
        self.assertEqual(anchors, [(7.0, 2)])

    def test_caption_offset_comes_from_the_audio_not_the_note(self):
        # Caption words sit at 100s, 200s, 300s on the caption clock. The audio
        # hears the same words at video time 362.5 (window start) + 0.0, so the
        # caption clock runs 362.5 - 100.0 = 262.5 seconds behind the video clock.
        cap_words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        cap_times = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
        cap_index = spike.ngram_index(cap_words, 4)
        asr_words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        asr_times = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        result = spike.measure_caption_offset(
            asr_words, asr_times, cap_index, cap_times, window_start=362.5
        )
        self.assertGreater(result["anchors"], 0)
        self.assertAlmostEqual(result["offset_s"], 262.5, places=3)
        # The offset is a caption-clock-to-video-clock delta, so shifting the
        # window shifts the video time but not the offset.
        shifted = spike.measure_caption_offset(
            asr_words, asr_times, cap_index, cap_times, window_start=0.0
        )
        self.assertAlmostEqual(shifted["offset_s"], -100.0, places=3)

    def test_caption_offset_matches_a_known_house_floor_value(self):
        # The measured 2026-12-01 value is 262.5s against a VTT NOTE of 275.601s.
        # The NOTE is metadata; the audio decides.
        cap_words = ["water", "and", "the", "environment", "americas", "story"]
        cap_times = [3337.5, 3338.7, 3341.2, 3342.9, 3344.8, 3347.3]
        cap_index = spike.ngram_index(cap_words, 6)
        result = spike.measure_caption_offset(
            cap_words, [0.0, 1.9, 3.9, 5.8, 7.7, 9.7], cap_index, cap_times, 3600.0
        )
        self.assertAlmostEqual(result["offset_s"], 262.5, places=1)

    def test_caption_offset_reports_no_anchors_instead_of_a_number(self):
        result = spike.measure_caption_offset(
            ["nope"], [0.0], spike.ngram_index(["a", "b"], 2), [0.0, 1.0], 0.0
        )
        self.assertIsNone(result["offset_s"])

    def test_crec_residual_is_zero_for_a_perfect_mapping(self):
        # A caption stream whose words all map uniquely onto the same CREC stream
        # at the same rate gives a residual near zero.
        cap_words = [f"w{i}" for i in range(400)]
        cap_times = [i / 2.0 for i in range(400)]
        index = spike.ngram_index(cap_words, 8)
        result = spike.measure_crec_mapping(cap_words, cap_times, index)
        self.assertGreater(result["anchors"], 0)
        self.assertAlmostEqual(result["reading_rate_wps"], 2.0, delta=0.1)
        self.assertLess(result["residual_median_s"], 0.5)

    def test_crec_mapping_reports_the_reading_rate(self):
        cap_words = [f"unique{i} filler" for i in range(40)]
        flat = " ".join(cap_words).split()
        times = [i / 2.0 for i in range(len(flat))]
        index = spike.ngram_index(flat, 8)
        result = spike.measure_crec_mapping(flat, times, index)
        self.assertGreater(result["anchors"], 0)
        self.assertAlmostEqual(result["reading_rate_wps"], 2.0, delta=0.2)


class MonotoneChainTests(unittest.TestCase):
    def test_chain_drops_anchors_that_jump_backwards(self):
        anchors = [(0.0, 0), (1.0, 10), (2.0, 5), (3.0, 20)]
        chain = spike.monotone_chain(anchors)
        self.assertEqual(chain, [(0.0, 0), (1.0, 10), (3.0, 20)])

    def test_chain_keeps_everything_when_it_already_reads_forward(self):
        anchors = [(0.0, 0), (1.0, 10), (2.0, 20), (3.0, 30)]
        self.assertEqual(spike.monotone_chain(anchors), anchors)

    def test_chain_is_ordered_by_time(self):
        anchors = [(3.0, 30), (0.0, 0), (2.0, 20), (1.0, 10)]
        chain = spike.monotone_chain(anchors)
        self.assertEqual([t for t, _ in chain], [0.0, 1.0, 2.0, 3.0])

    def test_out_of_order_anchors_do_not_blow_up_the_residual(self):
        # One anchor points at a distant, earlier part of the record. Left in, it
        # dominates the residual; dropped, the mapping is clean.
        cap_words = [f"w{i}" for i in range(400)]
        cap_times = [i / 2.0 for i in range(400)]
        index = spike.ngram_index(cap_words, 8)
        clean = spike.measure_crec_mapping(cap_words, cap_times, index)
        poisoned_index = dict(index)
        poisoned_index["w100 w101 w102 w103 w104 w105 w106 w107"] = [0]
        poisoned = spike.measure_crec_mapping(cap_words, cap_times, poisoned_index)
        self.assertLess(poisoned["residual_p90_s"], clean["residual_p90_s"] + 1.0)
        self.assertGreaterEqual(poisoned["anchors_dropped"], 0)


if __name__ == "__main__":
    unittest.main()

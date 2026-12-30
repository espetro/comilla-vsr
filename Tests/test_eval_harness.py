"""Tests for the evaluation harness.

The harness is the scorer of record, so its own behaviour needs a check that
does not depend on a model: error rates, normalization versioning, manifest
validation and the rule that a research-only suite can never gate a shipping
artifact.

Run with:

    uv run --no-project --python 3.12 python -m unittest discover -s Tests -p 'test_*.py'
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from comilla_eval import metrics, normalization, records, suites  # noqa: E402
from comilla_eval.runner import (  # noqa: E402
    argmax_agreement,
    find_clips,
    parse_sidecar,
    score_suite,
)


class NormalizationTests(unittest.TestCase):
    def test_case_and_punctuation_fold(self):
        self.assertEqual(normalization.normalize("Hello, World!", "en"), "hello world")

    def test_apostrophes_survive(self):
        self.assertEqual(normalization.normalize("don't", "en"), "don't")

    def test_unicode_punctuation_folds(self):
        self.assertEqual(normalization.normalize("it’s here", "en"), "it's here")

    def test_versions_are_versioned(self):
        self.assertEqual(normalization.NORMALIZATION_VERSION, "v1")
        self.assertIn(normalization.NORMALIZATION_VERSION, normalization.known_versions())

    def test_unknown_version_is_refused(self):
        with self.assertRaises(ValueError):
            normalization.normalize("hello", "en", version="v99")

    def test_old_versions_are_not_edited_by_new_ones(self):
        # A frozen version must keep producing the same output forever.
        first = normalization.normalize("Hello, World!", "en", version="v1")
        second = normalization.normalize("Hello, World!", "en", version="v1")
        self.assertEqual(first, second)


class MetricTests(unittest.TestCase):
    def test_perfect_match_is_zero(self):
        _metric, value, counts = metrics.error_rate("hello world", "hello world", "en")
        self.assertEqual(value, 0.0)
        self.assertEqual(counts.reference_units, 2)

    def test_substitution_is_counted(self):
        _metric, value, counts = metrics.error_rate("hello world", "hello word", "en")
        self.assertEqual(counts.substitutions, 1)
        self.assertEqual(counts.deletions, 0)
        self.assertEqual(counts.insertions, 0)
        self.assertAlmostEqual(value, 0.5)

    def test_deletion_and_insertion_are_counted(self):
        _metric, _value, counts = metrics.error_rate("a b c", "a c", "en")
        self.assertEqual(counts.deletions, 1)
        _metric, _value, counts = metrics.error_rate("a c", "a b c", "en")
        self.assertEqual(counts.insertions, 1)

    def test_cer_is_used_for_spaceless_scripts(self):
        self.assertEqual(metrics.metric_name("ja"), "cer")
        self.assertEqual(metrics.metric_name("zh"), "cer")
        self.assertEqual(metrics.metric_name("en"), "wer")

    def test_aggregation_is_corpus_level(self):
        one = metrics.word_counts("a b", "a c", "en")
        two = metrics.word_counts("d e f", "d e f", "en")
        total = metrics.aggregate([one, two])
        self.assertEqual(total.reference_units, 5)
        self.assertEqual(total.errors, 1)
        self.assertAlmostEqual(total.rate, 0.2)

    def test_normalization_is_applied_before_scoring(self):
        _metric, value, _counts = metrics.error_rate("Hello, World!", "hello world", "en")
        self.assertEqual(value, 0.0)


    def test_per_counts_phoneme_substitutions(self):
        metric, value, counts = metrics.error_rate_for_metric(
            "per", "B AA R K", "B AA R K AH0", "en"
        )
        self.assertEqual(metric, "per")
        self.assertEqual(counts.insertions, 1)
        self.assertAlmostEqual(value, 0.25)

    def test_label_quality_uses_word_error_counts(self):
        metric, value, counts = metrics.error_rate_for_metric(
            "label_quality", "one two three", "one two tree", "en"
        )
        self.assertEqual(metric, "label_quality")
        self.assertEqual(counts.substitutions, 1)
        self.assertAlmostEqual(value, 1 / 3)


    def test_sequence_similarity_counts_one_token_difference(self):
        self.assertAlmostEqual(
            metrics.sequence_similarity("the quick brown fox", "the quick brown cat", "en"),
            0.75,
        )

    def test_longest_verbatim_units_finds_contiguous_runs(self):
        self.assertEqual(
            metrics.longest_verbatim_units("one two three four", "one two tree four", "en"),
            2,
        )


class ManifestTests(unittest.TestCase):
    def _write(self, data):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "suite.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def _base(self, **overrides):
        data = {
            "id": "test-suite",
            "kind": "app-smoke",
            "provenance": {"status": "accepted"},
            "lang": "en",
            "clips_dir": "clips",
            "references": "refs.jsonl",
            "backend": {"kind": "fixture", "hypotheses": "hyp.jsonl"},
        }
        data.update(overrides)
        return data

    def test_research_only_suite_cannot_gate_shipping(self):
        path = self._write(self._base(kind="shipping-gate", provenance={"status": "research-only"}))
        with self.assertRaises(suites.ManifestError) as caught:
            suites.load_manifest(path)
        self.assertIn("accepted", str(caught.exception))

    def test_unknown_provenance_status_is_refused(self):
        path = self._write(self._base(provenance={"status": "public-domain"}))
        with self.assertRaises(suites.ManifestError):
            suites.load_manifest(path)

    def test_unknown_backend_kind_is_refused(self):
        path = self._write(self._base(backend={"kind": "magic"}))
        with self.assertRaises(suites.ManifestError):
            suites.load_manifest(path)

    def test_unknown_metric_is_refused(self):
        path = self._write(self._base(metric="made-up"))
        with self.assertRaises(suites.ManifestError):
            suites.load_manifest(path)

    def test_command_backend_needs_a_command(self):
        path = self._write(self._base(backend={"kind": "command"}))
        with self.assertRaises(suites.ManifestError):
            suites.load_manifest(path)

    def test_missing_field_is_refused(self):
        data = self._base()
        del data["clips_dir"]
        path = self._write(data)
        with self.assertRaises(suites.ManifestError):
            suites.load_manifest(path)


class RecordTests(unittest.TestCase):
    def test_record_needs_the_required_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            with self.assertRaises(ValueError):
                records.append_record(path, {"suite_id": "x"})

    def test_record_round_trips(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            row = {
                "suite_id": "x",
                "model_hash": "m",
                "dataset_hash": "d",
                "metric": "wer",
                "value": 0.5,
                "ts": "2026-12-23T00:00:00Z",
                "command": "cmd",
            }
            records.append_record(path, row)
            self.assertEqual(records.read_records(path), [row])


class FixtureRunTests(unittest.TestCase):
    def test_fixture_suite_scores_without_a_model(self):
        manifest = EVAL_DIR / "suites" / "fixture-smoke.json"
        suite = suites.load_manifest(manifest)
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory) / "results.jsonl"
            outcome = score_suite(suite, results_path=results)
            self.assertEqual(len(outcome.clips), 3)
            self.assertEqual(outcome.metric, "wer")
            self.assertGreater(outcome.value, 0.0)
            self.assertTrue(results.exists())
            rows = records.read_records(results)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["suite_id"], "fixture-smoke")
            self.assertIn("model_hash", rows[0])
            self.assertIn("dataset_hash", rows[0])

    def test_dry_run_writes_no_record(self):
        manifest = EVAL_DIR / "suites" / "fixture-smoke.json"
        suite = suites.load_manifest(manifest)
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory) / "results.jsonl"
            score_suite(suite, results_path=results, dry_run=True)
            self.assertFalse(results.exists())

    def test_parity_suite_reports_a_delta(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "clips").mkdir()
            (root / "clips" / "a.mp4").write_bytes(b"clip-a")
            (root / "clips" / "b.mp4").write_bytes(b"clip-b")
            (root / "refs.jsonl").write_text(
                '{"id": "a", "text": "one two"}\n{"id": "b", "text": "three four"}\n',
                encoding="utf-8",
            )
            (root / "hyp.jsonl").write_text(
                '{"id": "a", "text": "one two"}\n{"id": "b", "text": "three wrong"}\n',
                encoding="utf-8",
            )
            (root / "base.jsonl").write_text(
                '{"id": "a", "text": "one two"}\n{"id": "b", "text": "three four"}\n',
                encoding="utf-8",
            )
            manifest = root / "parity.json"
            manifest.write_text(
                json.dumps(
                    {
                        "id": "parity",
                        "kind": "runtime-parity",
                        "provenance": {"status": "research-only"},
                        "lang": "en",
                        "clips_dir": "clips",
                        "references": "refs.jsonl",
                        "backend": {"kind": "fixture", "hypotheses": "hyp.jsonl"},
                        "compare": {"kind": "fixture", "hypotheses": "base.jsonl"},
                        "thresholds": {"max_wer_delta": 0.3},
                    }
                ),
                encoding="utf-8",
            )
            suite = suites.load_manifest(manifest)
            outcome = score_suite(suite, results_path=root / "results.jsonl")
            self.assertEqual(outcome.metric, "wer_delta")
            # One substitution over four reference words is 0.25.
            self.assertAlmostEqual(outcome.value, 0.25)
            self.assertEqual(outcome.verdict, "pass")


    def test_observation_metric_fixtures_score(self):
        expected = {
            "fixture-per": ("per", 1 / 37),
            "fixture-label-quality": ("label_quality", 1 / 11),
            "fixture-data-yield": ("data_yield", (75 / 3600) / 3),
            "fixture-speaker-diversity": ("speaker_diversity", 90 / 135),
            "fixture-silence-hallucination": ("silence_hallucination_rate", 1 / 3),
            "fixture-crop-agreement": ("crop_agreement", (1 + 0.75 + 0.75) / 3),
            "fixture-memorisation": ("memorisation_rate", 1 / 3),
        }
        for suite_name, (metric, value) in expected.items():
            with self.subTest(suite=suite_name), tempfile.TemporaryDirectory() as directory:
                suite = suites.load_manifest(EVAL_DIR / "suites" / f"{suite_name}.json")
                outcome = score_suite(suite, results_path=Path(directory) / "results.jsonl")
                self.assertEqual(outcome.metric, metric)
                self.assertAlmostEqual(outcome.value, value, places=5)
                self.assertEqual(outcome.verdict, "pass")
                self.assertEqual((outcome.record or {}).get("dry_run"), False)

    def test_observation_metric_fixture_details(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory) / "results.jsonl"
            suite = suites.load_manifest(EVAL_DIR / "suites" / "fixture-data-yield.json")
            outcome = score_suite(suite, results_path=results)
            self.assertEqual((outcome.record or {}).get("source_video_count"), 2)
            self.assertAlmostEqual((outcome.record or {}).get("accepted_hours"), 75 / 3600, places=5)

            suite = suites.load_manifest(EVAL_DIR / "suites" / "fixture-speaker-diversity.json")
            outcome = score_suite(suite, results_path=results)
            self.assertEqual((outcome.record or {}).get("speaker_count"), 2)
            self.assertEqual((outcome.record or {}).get("speaker_diversity_basis"), "clip_seconds")

            suite = suites.load_manifest(EVAL_DIR / "suites" / "fixture-silence-hallucination.json")
            outcome = score_suite(suite, results_path=results)
            self.assertEqual((outcome.record or {}).get("silence_probes"), 3)
            self.assertEqual((outcome.record or {}).get("silence_hallucinations"), 1)


            suite = suites.load_manifest(EVAL_DIR / "suites" / "fixture-crop-agreement.json")
            outcome = score_suite(suite, results_path=results)
            self.assertEqual((outcome.record or {}).get("crop_pairs"), 1)
            self.assertEqual((outcome.record or {}).get("crop_variant_comparisons"), 3)
            split = (outcome.record or {}).get("silent_vs_audible") or {}
            self.assertEqual((split.get("audible") or {}).get("clips"), 2)
            self.assertEqual((split.get("silent") or {}).get("clips"), 1)
            reservations = (outcome.record or {}).get("article4_reservations") or {}
            self.assertEqual((reservations.get("fixture") or {}).get("not-reserved"), 3)

            suite = suites.load_manifest(EVAL_DIR / "suites" / "fixture-memorisation.json")
            outcome = score_suite(suite, results_path=results)
            self.assertEqual((outcome.record or {}).get("memorisation_probes"), 3)
            self.assertEqual((outcome.record or {}).get("memorisation_exact_matches"), 1)
            self.assertEqual((outcome.record or {}).get("memorisation_longest_verbatim_max"), 4)

            suite = suites.load_manifest(EVAL_DIR / "suites" / "fixture-label-quality.json")
            outcome = score_suite(suite, results_path=results)
            groups = (outcome.record or {}).get("label_quality_by_caption_kind")
            self.assertAlmostEqual(groups["manual"], 0.125, places=5)
            self.assertEqual(groups["uploaded-caption"], 0.0)
            languages = (outcome.record or {}).get("label_quality_by_language")
            self.assertAlmostEqual(languages["en"], 1 / 11, places=5)


    def test_shipping_gate_fails_tdm_dependent_reserved_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            references = root / "references.jsonl"
            rows = [
                {
                    "id": f"fixture-{number:02d}",
                    "text": "reserved training text",
                    "source": "fixture-source",
                    "rights_basis": "tdm-exception",
                    "tdm_reservation": "reserved",
                }
                for number in range(1, 4)
            ]
            references.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            hypotheses = root / "hypotheses.jsonl"
            hypotheses.write_text(
                "".join(
                    json.dumps({"id": f"fixture-{number:02d}", "text": "other text"}) + "\n"
                    for number in range(1, 4)
                ),
                encoding="utf-8",
            )
            manifest = root / "suite.json"
            manifest.write_text(
                json.dumps(
                    {
                        "id": "reserved-tdm-fixture",
                        "kind": "shipping-gate",
                        "provenance": {"status": "accepted", "register": "fixture"},
                        "lang": "en",
                        "metric": "wer",
                        "clips_dir": str(EVAL_DIR / "fixtures" / "clips"),
                        "references": str(references),
                        "backend": {"kind": "fixture", "hypotheses": str(hypotheses)},
                        "thresholds": {"max_wer": 1.0},
                    }
                ),
                encoding="utf-8",
            )
            outcome = score_suite(suites.load_manifest(manifest), results_path=root / "results.jsonl")
            self.assertEqual(outcome.verdict, "fail")
            self.assertTrue(any("Article 4(3)" in failure for failure in outcome.failures))

    def test_gray_clips_are_discovered(self):
        with tempfile.TemporaryDirectory() as directory:
            clips = Path(directory) / "clips"
            clips.mkdir()
            (clips / "a.gray").write_bytes(b"x" * 88 * 88)
            (clips / "ignore.txt").write_text("no", encoding="utf-8")
            found = find_clips(clips)
            self.assertEqual([p.name for p in found], ["a.gray"])

    def test_sidecar_parses_argmax_and_windows(self):
        sidecar = parse_sidecar(
            "noise\nCOMILLA_EVAL "
            '{"argmax": [0, 2, 2], "encode_ms": 12.5, '
            '"window_latency_ms": {"37": 10.0}, "greedy_text": "hi"}\n'
        )
        self.assertEqual(sidecar.argmax, (0, 2, 2))
        self.assertEqual(sidecar.encode_ms, 12.5)
        self.assertEqual(sidecar.window_latency_ms, {"37": 10.0})
        self.assertEqual(sidecar.greedy_text, "hi")
        self.assertIsNone(sidecar.decode_ms)
        self.assertAlmostEqual(argmax_agreement((0, 2, 2), (0, 2, 9)), 2 / 3)
        sidecar = parse_sidecar('COMILLA_EVAL {"decode_ms": 41.2}\n')
        self.assertEqual(sidecar.decode_ms, 41.2)

    def test_empty_reference_is_kept_out_of_wer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "clips").mkdir()
            (root / "clips" / "talk.mp4").write_bytes(b"talk")
            (root / "clips" / "probe.mp4").write_bytes(b"probe")
            (root / "refs.jsonl").write_text(
                '{"id": "talk", "text": "one two"}\n{"id": "probe", "text": ""}\n',
                encoding="utf-8",
            )
            (root / "hyp.jsonl").write_text(
                '{"id": "talk", "text": "one two"}\n{"id": "probe", "text": "garbage words"}\n',
                encoding="utf-8",
            )
            (root / "base.jsonl").write_text(
                '{"id": "talk", "text": "one two"}\n{"id": "probe", "text": "other garbage"}\n',
                encoding="utf-8",
            )
            manifest = root / "parity.json"
            manifest.write_text(
                json.dumps(
                    {
                        "id": "parity-empty-ref",
                        "kind": "runtime-parity",
                        "provenance": {"status": "research-only"},
                        "lang": "en",
                        "clips_dir": "clips",
                        "references": "refs.jsonl",
                        "backend": {"kind": "fixture", "hypotheses": "hyp.jsonl"},
                        "compare": {"kind": "fixture", "hypotheses": "base.jsonl"},
                        "thresholds": {"max_wer_delta": 0.01},
                    }
                ),
                encoding="utf-8",
            )
            suite = suites.load_manifest(manifest)
            outcome = score_suite(suite, results_path=root / "results.jsonl")
            self.assertEqual(outcome.counts.reference_units, 2)
            self.assertAlmostEqual(outcome.value, 0.0)
            self.assertEqual(outcome.verdict, "pass")

    def test_command_sidecar_records_argmax_agreement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "clips").mkdir()
            (root / "clips" / "a.gray").write_bytes(b"clip")
            (root / "refs.jsonl").write_text(
                '{"id": "a", "text": "one two"}\n', encoding="utf-8"
            )
            candidate = root / "candidate.py"
            reference = root / "reference.py"
            candidate.write_text(
                "import sys\n"
                "print('one two')\n"
                "print('COMILLA_EVAL {\"argmax\": [1, 2, 3], "
                "\"encode_ms\": 11, \"window_latency_ms\": {\"37\": 9.5}, "
                "\"greedy_text\": \"one two\"}', file=sys.stderr)\n",
                encoding="utf-8",
            )
            reference.write_text(
                "import sys\n"
                "print('one two')\n"
                "print('COMILLA_EVAL {\"argmax\": [1, 2, 9], "
                "\"encode_ms\": 12, \"window_latency_ms\": {\"37\": 10.0}, "
                "\"greedy_text\": \"one two\"}', file=sys.stderr)\n",
                encoding="utf-8",
            )
            manifest = root / "parity.json"
            manifest.write_text(
                json.dumps(
                    {
                        "id": "parity-sidecar",
                        "kind": "runtime-parity",
                        "provenance": {"status": "research-only"},
                        "lang": "en",
                        "clips_dir": "clips",
                        "references": "refs.jsonl",
                        "backend": {
                            "kind": "command",
                            "command": ["python3", str(candidate)],
                            "args": ["{clip}"],
                        },
                        "compare": {
                            "kind": "command",
                            "command": ["python3", str(reference)],
                            "args": ["{clip}"],
                        },
                        "thresholds": {
                            "max_wer_delta": 0.01,
                            "min_argmax_agreement": 0.5,
                        },
                    }
                ),
                encoding="utf-8",
            )
            suite = suites.load_manifest(manifest)
            outcome = score_suite(suite, results_path=root / "results.jsonl")
            self.assertEqual(outcome.verdict, "pass")
            row = records.read_records(root / "results.jsonl")[0]
            self.assertEqual(row["argmax_agreement"], 0.666667)
            self.assertEqual(row["window_latency_ms"]["37"], 9.5)
            self.assertEqual(row["compare_window_latency_ms"]["37"], 10.0)
            self.assertEqual(row["greedy_wer_delta"], 0.0)

    def test_dataset_hash_changes_when_the_references_change(self):
        manifest = EVAL_DIR / "suites" / "fixture-smoke.json"
        suite = suites.load_manifest(manifest)
        clips = sorted(suite.clips_dir.glob("*.mp4"))
        first = suites.dataset_hash(clips, suite.references)
        with tempfile.TemporaryDirectory() as directory:
            other = Path(directory) / "refs.jsonl"
            other.write_text('{"id": "fixture-01", "text": "different"}\n', encoding="utf-8")
            second = suites.dataset_hash(clips, other)
        self.assertNotEqual(first, second)


class WindowLatencyThresholdTests(unittest.TestCase):
    def _run(self, directory, thresholds, compare_windows):
        root = Path(directory)
        (root / "clips").mkdir()
        (root / "clips" / "a.gray").write_bytes(b"clip")
        (root / "refs.jsonl").write_text(
            '{"id": "a", "text": "one two"}\n', encoding="utf-8"
        )
        candidate = root / "candidate.py"
        reference = root / "reference.py"
        candidate.write_text(
            "import sys\n"
            "print('one two')\n"
            "print('COMILLA_EVAL {\"window_latency_ms\": {\"37\": 100.0}}', "
            "file=sys.stderr)\n",
            encoding="utf-8",
        )
        windows = json.dumps(compare_windows)
        reference.write_text(
            "import sys\n"
            "print('one two')\n"
            f"print('COMILLA_EVAL {{\"window_latency_ms\": {windows}}}', "
            "file=sys.stderr)\n",
            encoding="utf-8",
        )
        manifest = root / "parity.json"
        manifest.write_text(
            json.dumps(
                {
                    "id": "parity-latency",
                    "kind": "runtime-parity",
                    "provenance": {"status": "research-only"},
                    "lang": "en",
                    "clips_dir": "clips",
                    "references": "refs.jsonl",
                    "backend": {
                        "kind": "command",
                        "command": ["python3", str(candidate)],
                        "args": ["{clip}"],
                    },
                    "compare": {
                        "kind": "command",
                        "command": ["python3", str(reference)],
                        "args": ["{clip}"],
                    },
                    "thresholds": thresholds,
                }
            ),
            encoding="utf-8",
        )
        suite = suites.load_manifest(manifest)
        return score_suite(suite, results_path=root / "results.jsonl")

    def test_no_latency_threshold_is_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            outcome = self._run(directory, {"max_wer_delta": 0.01}, {"37": 99999.0})
            self.assertEqual(outcome.verdict, "pass")
            self.assertNotIn("window_latency_thresholds", outcome.record)

    def test_met_latency_threshold_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            outcome = self._run(
                directory,
                {"max_compare_window_latency_ms_37": 552.0},
                {"37": 367.7},
            )
            self.assertEqual(outcome.verdict, "pass")
            self.assertEqual(outcome.failures, [])
            checked = outcome.record["window_latency_thresholds"]
            self.assertEqual(checked["max_compare_window_latency_ms_37@T37"]["bound_ms"], 552.0)
            self.assertEqual(checked["max_compare_window_latency_ms_37@T37"]["observed_ms"], 367.7)

    def test_exceeded_latency_threshold_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            outcome = self._run(
                directory,
                {"max_compare_window_latency_ms_37": 552.0},
                {"37": 900.0},
            )
            self.assertEqual(outcome.verdict, "fail")
            self.assertTrue(
                any("window latency" in f and "900.0 ms" in f for f in outcome.failures)
            )

    def test_unreported_window_length_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            outcome = self._run(
                directory,
                {"max_compare_window_latency_ms_151": 997.0},
                {"37": 100.0},
            )
            self.assertEqual(outcome.verdict, "fail")
            self.assertTrue(any("T=151" in f for f in outcome.failures))

    def test_candidate_side_latency_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            outcome = self._run(
                directory,
                {"max_window_latency_ms_37": 50.0},
                {"37": 10.0},
            )
            self.assertEqual(outcome.verdict, "fail")
            self.assertTrue(any("100.0 ms" in f for f in outcome.failures))

    def test_unsuffixed_bound_covers_every_reported_length(self):
        with tempfile.TemporaryDirectory() as directory:
            outcome = self._run(
                directory,
                {"max_compare_window_latency_ms": 500.0},
                {"37": 100.0, "73": 600.0},
            )
            self.assertEqual(outcome.verdict, "fail")
            self.assertTrue(any("T=73" in f for f in outcome.failures))
            self.assertFalse(any("T=37" in f for f in outcome.failures))


class ShippingGatePopulationTests(unittest.TestCase):
    def test_shipping_suite_is_populated_with_manual_reference_metadata(self):
        path = EVAL_DIR / "suites" / "shipping-permissive-v1.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        suite = suites.load_manifest(path)
        self.assertTrue(suite.is_shipping_gate)
        self.assertEqual(suite.provenance_status, "accepted")
        data = raw["data"]
        self.assertEqual(data["status"], "ready")
        self.assertEqual(data["eligible_clips"], 50)
        self.assertEqual(data["eligible_speakers"], 25)
        self.assertEqual(len(data["clips"]), 50)

        rows = suites.load_reference_metadata(suite.references)
        self.assertEqual(len(rows), 50)
        self.assertEqual(sorted(rows), sorted(data["clips"]))
        speakers = {row["speaker"] for row in rows.values()}
        self.assertEqual(len(speakers), 25)
        for row in rows.values():
            self.assertEqual(row["caption_kind"], "subs")
            self.assertEqual(row["speech_mode"], "audible")
            self.assertEqual(row["source"], "YouTube-Commons")
            self.assertEqual(row["rights_basis"], "licence")
            self.assertEqual(row["tdm_reservation"], "reserved")
            self.assertGreater(row["clip_seconds"], 0)
            self.assertTrue(row["source_video_id"])
            self.assertTrue(row["text"].strip())

    def test_research_reference_suite_uses_the_same_references(self):
        shipping = suites.load_manifest(EVAL_DIR / "suites" / "shipping-permissive-v1.json")
        reference = suites.load_manifest(EVAL_DIR / "suites" / "research-reference-en-heldout.json")
        self.assertEqual(reference.kind, "research-reference")
        self.assertEqual(reference.clips_dir, shipping.clips_dir)
        self.assertEqual(reference.references, shipping.references)
        self.assertIn("eval/backends/mlx.py", reference.backend.command)


class GridEvalSetTests(unittest.TestCase):
    COMMANDS = {"bin", "lay", "place", "set"}
    COLORS = {"blue", "green", "red", "white"}
    PREPS = {"at", "by", "in", "with"}
    DIGITS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}
    ADVERBS = {"again", "now", "please", "soon"}

    def test_manifest_is_accepted_runtime_parity(self):
        suite = suites.load_manifest(EVAL_DIR / "suites" / "vsr-eval-grid.json")
        self.assertEqual(suite.id, "vsr-eval-grid")
        self.assertEqual(suite.kind, "runtime-parity")
        self.assertEqual(suite.provenance_status, "accepted")
        self.assertIsNotNone(suite.compare)
        self.assertFalse(suite.is_shipping_gate)

    def test_references_are_grid_sentences_normalized_v1(self):
        path = EVAL_DIR / "datasets" / "vsr-eval-grid" / "references.jsonl"
        subset = json.loads((EVAL_DIR / "datasets" / "vsr-eval-grid" / "subset.json").read_text(encoding="utf-8"))
        rows = suites.load_reference_rows(path)
        self.assertEqual(len(rows), 40)
        self.assertEqual(sorted(rows), sorted(subset["clips"]))
        speakers = set()
        for clip_id, text in rows.items():
            self.assertRegex(clip_id, r"^s(1|2|4|29)_[a-z]{4}[1-9z][anps]$")
            speakers.add(clip_id.split("_", 1)[0])
            folded = normalization.normalize(text, "en")
            self.assertEqual(folded, text)
            self.assertEqual(normalization.normalize(text, "en", version="v1"), text)
            words = folded.split()
            self.assertEqual(len(words), 6, clip_id)
            self.assertIn(words[0], self.COMMANDS)
            self.assertIn(words[1], self.COLORS)
            self.assertIn(words[2], self.PREPS)
            self.assertEqual(len(words[3]), 1)
            self.assertIn(words[4], self.DIGITS)
            self.assertIn(words[5], self.ADVERBS)
        self.assertEqual(speakers, {"s1", "s2", "s4", "s29"})


class MediaPipeGridEvalSetTests(unittest.TestCase):
    def test_manifest_mirrors_the_vision_grid_suite(self):
        suite = suites.load_manifest(EVAL_DIR / "suites" / "vsr-eval-grid-mediapipe.json")
        vision = suites.load_manifest(EVAL_DIR / "suites" / "vsr-eval-grid.json")
        self.assertEqual(suite.id, "vsr-eval-grid-mediapipe")
        self.assertEqual(suite.kind, vision.kind)
        self.assertEqual(suite.provenance_status, vision.provenance_status)
        self.assertEqual(suite.lang, vision.lang)
        self.assertEqual(suite.thresholds, vision.thresholds)
        self.assertIsNotNone(suite.compare)
        self.assertEqual(suite.compare.describe(), vision.compare.describe())
        # Same references, different clip directory: only the crop path differs.
        vision_rows = suites.load_reference_rows(vision.references)
        mp_rows = suites.load_reference_rows(suite.references)
        self.assertEqual(vision_rows, mp_rows)
        self.assertNotEqual(suite.clips_dir, vision.clips_dir)
        self.assertTrue(suite.clips_dir.parent.name.endswith("mediapipe"))


if __name__ == "__main__":
    unittest.main()

"""python test_lowlabel.py (needs torch and numpy)."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grid_prepare  # noqa: E402
import lowlabel  # noqa: E402
import lowlabel_decode  # noqa: E402

SENTENCE = "bin blue at f two now".split()


def peaked(tokens: list[int], size: int) -> np.ndarray:
    """A CTC output that says `tokens`, with a blank between every pair."""
    path = [step for token in tokens for step in (token, token, 0)]
    scores = np.full((len(path), size), -8.0)
    scores[np.arange(len(path)), path] = 8.0
    return scores - np.log(np.exp(scores).sum(1, keepdims=True))


class LowLabel(unittest.TestCase):
    def test_words_are_distinct_in_phones(self):
        self.assertEqual(len(lowlabel.LEXICON), 51)
        self.assertEqual(len({tuple(p) for p in lowlabel.LEXICON.values()}), 51)

    def test_beam_search_and_greedy_read_back_a_sentence(self):
        for units in ("chars", "phones"):
            vocab = lowlabel.vocabulary(units, decoder=False)
            tokens = lowlabel.encode(SENTENCE, units, vocab)
            log_probs = peaked(tokens, len(vocab))
            self.assertEqual(lowlabel_decode.beam_search(log_probs, units, vocab), SENTENCE)
            best = torch.unique_consecutive(torch.from_numpy(log_probs.argmax(1))).tolist()
            self.assertEqual(lowlabel.words_from_tokens([t for t in best if t], units, vocab), SENTENCE)

    def test_beam_search_keeps_a_doubled_letter(self):
        vocab = lowlabel.vocabulary("chars", decoder=False)
        log_probs = peaked(lowlabel.encode(["green", "three"], "chars", vocab), len(vocab))
        self.assertEqual(lowlabel_decode.beam_search(log_probs, "chars", vocab), ["green", "three"])

    def test_word_errors(self):
        self.assertEqual(lowlabel.word_errors(SENTENCE, SENTENCE), 0)
        self.assertEqual(lowlabel.word_errors(SENTENCE, SENTENCE[1:] + ["now"]), 2)

    def test_segments_stay_inside_the_clip_and_the_limit(self):
        words = [(w, 10 * i + 5, 10 * i + 15) for i, w in enumerate(SENTENCE)]
        rng = random.Random(0)
        for _ in range(500):
            chosen, start, end = lowlabel.segment(words, 75, rng)
            self.assertTrue(1 <= len(chosen) <= 3)
            self.assertTrue(0 <= start < end <= 75 and end - start <= lowlabel.SEGMENT_FRAMES)

    def test_alignment_folder_is_picked_by_sentence_names(self):
        words = {(6, "bbaf1a"): [], (6, "bbaf2n"): [], (5, "lgap3s"): []}
        self.assertEqual(grid_prepare.alignment_folder({"bbaf1a", "bbaf2n"}, words), 6)
        with self.assertRaises(SystemExit):
            grid_prepare.alignment_folder({"bbaf1a", "zzzz9z"}, words)

    def test_frame_normalisation_ignores_other_frames(self):
        model = torch.nn.Sequential(torch.nn.Conv3d(1, 64, 3, padding=1), torch.nn.BatchNorm3d(64))
        lowlabel.replace_batch_norm(model)
        clip = torch.randn(1, 1, 4, 8, 8)
        other = clip.clone()
        other[:, :, 3] += 100  # the convolution reaches one frame back, so compare frames 0 and 1
        torch.testing.assert_close(model(clip)[:, :, :2], model(other)[:, :, :2])

    def test_pretrained_norm_scale_and_offset_survive_the_swap(self):
        model = torch.nn.Sequential(torch.nn.BatchNorm2d(64))
        with torch.no_grad():
            model[0].weight.fill_(3.0)
            model[0].bias.fill_(-2.0)
        lowlabel.replace_batch_norm(model)
        torch.testing.assert_close(model[0].norm.weight, torch.full((64,), 3.0))
        torch.testing.assert_close(model[0].norm.bias, torch.full((64,), -2.0))

    def test_safetensors_reader_returns_only_the_prefixed_tensors(self):
        values = np.arange(6, dtype=np.float32).tobytes()
        header = json.dumps({"keep.a": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
                             "drop.b": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]}}).encode()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            path.write_bytes(len(header).to_bytes(8, "little") + header + values)
            tensors = lowlabel.read_safetensors(path, "keep.")
        self.assertEqual(list(tensors), ["a"])
        torch.testing.assert_close(tensors["a"], torch.tensor([[0.0, 1.0], [2.0, 3.0]]))

    def test_spatial_max_pool_matches_max_pool3d_without_time_overlap(self):
        clip = torch.randn(2, 3, 5, 9, 10)
        reference = torch.nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))(clip)
        pooled = lowlabel.SpatialMaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))(clip)
        torch.testing.assert_close(pooled, reference)

    def test_spatial_max_pool_rejects_time_overlap(self):
        with self.assertRaises(ValueError):
            lowlabel.SpatialMaxPool3d((3, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: MIT
"""Tests of the Python module. Needs only Python itself."""
import array
import cmath
import math
import random
import sys
import threading
import unittest

import audiofeat


def noise(size):
    generator = random.Random(1)
    return array.array("f", (generator.uniform(-0.5, 0.5) for _ in range(size)))


class Tests(unittest.TestCase):
    def test_spectrogram_matches_definition(self):
        signal = noise(100)
        result = audiofeat.Extractor(fft_size=20, hop=10, center=False, mels=2, mfccs=1)
        rows = result.spectrogram(signal).tolist()
        self.assertEqual(len(rows), 9)
        for r, row in enumerate(rows):
            for k, value in enumerate(row):
                total = sum(signal[r * 10 + i] * (0.5 - 0.5 * math.cos(math.tau * i / 20))
                            * cmath.exp(-1j * math.tau * i * k / 20) for i in range(20))
                self.assertAlmostEqual(value, abs(total) ** 2, places=5)

    def test_shapes(self):
        signal = noise(22050)
        extractor = audiofeat.Extractor(mels=64, mfccs=13)
        self.assertEqual(extractor.spectrogram(signal).shape, (44, 1025))
        self.assertEqual(extractor.mel(signal).shape, (44, 64))
        self.assertEqual(extractor.log_mel(signal).shape, (44, 64))
        self.assertEqual(extractor.mfcc(signal).shape, (44, 13))
        self.assertEqual(extractor.mel_weights().shape, (64, 1025))
        self.assertEqual(extractor.mfcc(array.array("f")).tolist(), [])
        self.assertIn("44 frames of 13", repr(extractor.mfcc(signal)))

    def test_result_can_be_shared_without_copying(self):
        features = audiofeat.patches(array.array("f", range(6)), 3, hop=3)
        view = memoryview(features)
        self.assertEqual((view.format, view.shape, view.strides), ("f", (2, 3), (12, 4)))
        self.assertTrue(view.readonly and view.c_contiguous)
        del features  # The view keeps the values alive.
        self.assertEqual(view.tolist(), [[0, 1, 2], [3, 4, 5]])

    def test_sample_formats(self):
        integers = array.array("h", [0, 16384, -32768, 8192])
        floats = [0, 0.5, -1, 0.25]
        for signal in (integers, array.array("d", floats), array.array("f", floats)):
            self.assertEqual(audiofeat.patches(signal, 4, 1).tolist(), [floats])

    def test_errors(self):
        extractor = audiofeat.Extractor()
        for wrong in (None, [0.5], "text"):
            self.assertRaises(TypeError, extractor.mfcc, wrong)
        self.assertRaises(TypeError, extractor.mfcc, b"bytes")
        table = memoryview(noise(4)).cast("B").cast("f", (2, 2))
        self.assertRaises(ValueError, extractor.mfcc, table)
        self.assertRaises(BufferError, extractor.mfcc, memoryview(noise(4))[::2])
        for wrong in ({"mels": 0}, {"hop": -1}, {"window": "x"}, {"high": 1e6}):
            self.assertRaises(ValueError, audiofeat.Extractor, **wrong)
        self.assertRaises(TypeError, audiofeat.Extractor, hopp=1)
        self.assertRaises(TypeError, audiofeat.Features)
        self.assertRaises(ValueError, audiofeat.patches, noise(4), 0, 1)

    def test_signal_is_released(self):
        signal = noise(3000)
        before = sys.getrefcount(signal)
        for _ in range(100):
            audiofeat.Extractor().mfcc(signal)
        self.assertRaises(ValueError, audiofeat.patches, signal, 1, 0)
        self.assertEqual(sys.getrefcount(signal), before)
        signal.append(0)  # Would fail if the module still held on to it.

    def test_threads(self):
        signal, extractor, results = noise(50000), audiofeat.Extractor(threads=2), []
        expected = extractor.mfcc(signal).tolist()
        workers = [threading.Thread(target=lambda: results.append(extractor.mfcc(signal).tolist()))
                   for _ in range(8)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        self.assertEqual(results, [expected] * 8)


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from board import inspect_bundle, parse
from onnx_lab import letterbox
from prepare import calibration


class Checks(unittest.TestCase):
    def test_padding(self):
        image = np.zeros((10, 20, 3), np.uint8)
        result = letterbox(image, 32)
        self.assertEqual(result.shape, (32, 32, 3))
        self.assertTrue((result[:8] == 114).all())
        self.assertTrue((result[8:24] == 0).all())

    def test_existing_output_is_untouched(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cv2.imwrite(str(root / "img.png"), np.zeros((10, 10, 3), np.uint8))
            dest = root / "calib"
            self.assertEqual(calibration(root, dest, 32, 10), 1)
            before = (dest / "00000.png").read_bytes()
            with self.assertRaises(FileExistsError):
                calibration(root, dest, 64, 1)
            self.assertEqual((dest / "00000.png").read_bytes(), before)

    def test_empty_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                inspect_bundle(Path(folder))

    def test_zero_is_valid(self):
        self.assertEqual(parse("0 object is detected\ntc-nn-app finish")["flags"], [])

    def test_interrupted(self):
        row = parse("1 object is detected\nclass: 12 score: 98.6229\n[ERROR] SIGINT")
        self.assertIn("interrupted", row["flags"])
        self.assertEqual(row["detections"][0]["raw_score"], 98.6229)

    def test_score_formats(self):
        cases = {"9.1e-2": 0.091, "1E+1": 10.0, "0.85": 0.85, ".7": 0.7, "10": 10.0}
        for token, expected in cases.items():
            with self.subTest(token=token):
                row = parse(f"1 object is detected\nclass: 1 score: {token}\ntc-nn-app finish")
                self.assertEqual(row["detections"][0]["raw_score"], expected)

    def test_invalid_scores(self):
        for token in ("9.1junk", "9.1e-", "9.1.2", "1e999", "NaN", "inf", ""):
            with self.subTest(token=token), self.assertRaises(ValueError):
                parse(f"1 object is detected\nclass: 1 score: {token}\ntc-nn-app finish")

    def test_incomplete_log(self):
        with self.assertRaises(ValueError):
            parse("2 objects are detected\nclass: 0 score: 0.8")

    def test_multiple_runs(self):
        with self.assertRaises(ValueError):
            parse("0 object is detected\n0 object is detected")


if __name__ == "__main__":
    unittest.main()

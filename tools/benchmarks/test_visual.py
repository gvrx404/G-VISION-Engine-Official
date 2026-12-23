import unittest
from visual import PIXELS, compare_rgba


class VisualTests(unittest.TestCase):
    def test_matching_and_changed_pixels(self):
        baseline = bytes(PIXELS * 4)
        self.assertTrue(compare_rgba(baseline, baseline)["pass"])
        changed = bytes([255]) * len(baseline)
        result = compare_rgba(changed, baseline)
        self.assertFalse(result["pass"])
        self.assertEqual(result["bad_pixels"], PIXELS)

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            compare_rgba(b"", b"")

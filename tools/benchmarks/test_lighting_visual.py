import tempfile
import unittest
from pathlib import Path

from lighting_visual import compare_sequence


class LightingVisualTests(unittest.TestCase):
    def test_detects_fixed_camera_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = bytes(256 * 256 * 4)
            for i in range(87, 97):
                (root / f"frame-{i}.rgba").write_bytes(data)
            self.assertTrue(compare_sequence(root, root)["pass"])
            (root / "frame-90.rgba").write_bytes(bytes([255]) * len(data))
            self.assertFalse(compare_sequence(root, root)["pass"])


if __name__ == "__main__":
    unittest.main()

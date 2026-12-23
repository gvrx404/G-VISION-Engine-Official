"""Regression checks for the README progress SVG generators."""
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import render_status


class ProgressLayoutTests(unittest.TestCase):
    @patch("render_status.revision", return_value="test")
    def test_map_contains_every_tracked_deliverable(self, _revision):
        root = ET.fromstring(render_status.render_map())
        ns = {"s": "http://www.w3.org/2000/svg"}
        phases, groups = render_status.load()
        total = render_status.summary(phases, groups)["total"]
        self.assertEqual(len(root.findall(".//s:title", ns)), total)
        for rect in root.findall(".//s:rect", ns):
            self.assertGreaterEqual(float(rect.attrib["width"]), 0)
            self.assertGreaterEqual(float(rect.attrib["height"]), 0)

    def test_wrap_preserves_long_identifiers(self):
        name = "TerrainCollisionStreaming" * 8
        lines = render_status.wrap(name)
        self.assertGreater(len(lines), 1)
        self.assertEqual("".join(lines), name)

    @patch("render_status.revision", return_value="test")
    def test_generated_text_stays_inside_canvas(self, _revision):
        ns = {"s": "http://www.w3.org/2000/svg"}
        for render in (render_status.render_overview, render_status.render):
            root = ET.fromstring(render())
            _, _, width, height = map(float, root.attrib["viewBox"].split())
            for text in root.findall(".//s:text", ns):
                x, y = float(text.attrib["x"]), float(text.attrib["y"])
                self.assertTrue(0 <= x <= width and 0 < y < height, text.text)


if __name__ == "__main__":
    unittest.main()

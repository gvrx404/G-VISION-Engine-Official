import unittest
import json
from unittest.mock import patch
import xml.etree.ElementTree as ET

import history


class HistoryTests(unittest.TestCase):
    def test_chart_and_daily_change(self):
        def point(date, done, total):
            counts = {"done": done, "partial": 1, "total": total}
            return {"date": date, "production": counts}
        points = [point("2026-12-20", 2, 10), point("2026-12-22", 4, 12)]
        chart = history.chart(points, "production", "Integration")
        ET.fromstring(chart)
        self.assertIn('stroke-dasharray="6 5"', chart)
        page = history.page(points)
        self.assertIn("<td>+2</td>", page)
        self.assertIn("4/12", page)

    @patch("history.load", return_value={"series": "fresh"})
    @patch("history.git")
    def test_reset_skips_prior_series_and_keeps_last_change_per_utc_day(self, git, _load):
        def run(*args):
            if args[0] == "log":
                self.assertEqual(args[-1], "tools/progress/integration.json")
                return "new 172804\nearlier 172800\nfirst 172799\nold 86400\n"
            key = args[1].split(":")[0]
            return json.dumps({"series": "legacy" if key == "old" else "fresh",
                               "groups": [{"items": [{"status": "done" if key == "new" else "planned"}]}]})
        git.side_effect = run
        points = history.collect()
        self.assertEqual([p["date"] for p in points], ["1970-01-02", "1970-01-03"])
        self.assertEqual([p["production"]["done"] for p in points], [0, 1])
        self.assertNotIn("Prototype", history.page(points))

    def test_empty_history_renders(self):
        self.assertIn("Daily totals", history.page([]))

    @patch("history.load", return_value={"series": "fresh"})
    @patch("history.git")
    def test_malformed_old_snapshot_keeps_newer_history(self, git, _load):
        def run(*args):
            if args[0] == "log":
                return "new 172804\nbroken 172800\nold 172799\n"
            key = args[1].split(":")[0]
            if key == "broken":
                return '{"series": "fresh", invalid}'
            return json.dumps({"series": "fresh", "groups": [
                {"items": [{"status": "done"}]}
            ]})

        git.side_effect = run
        points = history.collect()
        self.assertEqual([point["date"] for point in points], ["1970-01-03"])
        self.assertEqual(points[0]["production"]["done"], 1)


if __name__ == "__main__":
    unittest.main()

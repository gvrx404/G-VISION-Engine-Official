import unittest
import xml.etree.ElementTree as ET

import history


class HistoryTests(unittest.TestCase):
    def test_chart_and_daily_change(self):
        def point(date, done, total):
            counts = {"done": done, "partial": 1, "total": total}
            return {"date": date, "overall": counts, "prototype": counts, "production": counts}
        points = [point("2026-12-20", 2, 10), point("2026-12-22", 4, 12)]
        chart = history.chart(points, "overall", "Overall")
        ET.fromstring(chart)
        self.assertIn('stroke-dasharray="6 5"', chart)
        page = history.page(points)
        self.assertIn("<td>+2</td>", page)
        self.assertIn("4/12", page)

    def test_empty_history_renders(self):
        self.assertIn("Daily totals", history.page([]))


if __name__ == "__main__":
    unittest.main()

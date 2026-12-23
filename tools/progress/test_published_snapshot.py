import unittest
from unittest.mock import patch

import server


class PublishedSnapshotTests(unittest.TestCase):
    @patch("server.load", return_value=([], []))
    @patch("server.git")
    def test_published_head_uses_source_revision(self, git, _load):
        def run(*args):
            if args[0] == "log":
                self.assertIn(":(exclude)progress.html", args)
                return "abc123\x1fEngine change\x1f2026-12-23T00:00:00Z"
            if args[0] == "branch":
                return "main"
            return ""
        git.side_effect = run
        with patch("server.summary", return_value={}):
            data = server.snapshot(published=True)
        self.assertEqual(data["head"], "abc123")
        self.assertEqual(data["commits"][0]["subject"], "Engine change")


if __name__ == "__main__":
    unittest.main()

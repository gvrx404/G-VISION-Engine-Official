import unittest
from unittest.mock import patch

import server


class PublishedSnapshotTests(unittest.TestCase):
    @patch("server.load", return_value={"series": "test", "groups": []})
    @patch("server.git")
    def test_published_head_uses_source_revision(self, git, _load):
        def run(*args):
            if args[0] == "log":
                self.assertIn(":(exclude)progress.html", args)
                return "abc123"
            if args[0] == "branch":
                return "main"
            return ""
        git.side_effect = run
        data = server.snapshot(published=True)
        self.assertEqual(data["head"], "abc123")
        self.assertEqual(data["series"], "test")
        self.assertNotIn("phases", data)


if __name__ == "__main__":
    unittest.main()

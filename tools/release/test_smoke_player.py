import io
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from smoke_player import run


class SmokePlayerTests(unittest.TestCase):
    @patch("smoke_player.subprocess.run")
    def test_run_captures_text_and_bounds_each_process(self, process):
        process.return_value = subprocess.CompletedProcess(["player"], 0, "passed\n", "")
        output = io.StringIO()

        with redirect_stdout(output):
            run(["player", "--smoke-project", "project"])

        process.assert_called_once_with(
            ["player", "--smoke-project", "project"], capture_output=True, text=True, timeout=90, env=None
        )
        self.assertEqual(output.getvalue(), "passed\n")

    @patch("smoke_player.subprocess.run")
    def test_run_reports_nonzero_status_and_process_output(self, process):
        process.return_value = subprocess.CompletedProcess(["player"], 2, "", "bad project\n")
        error_output = io.StringIO()

        with redirect_stderr(error_output), self.assertRaisesRegex(RuntimeError, "status 2"):
            run(["player", "--smoke-project", "project"])

        self.assertEqual(error_output.getvalue(), "bad project\n")

    @patch("smoke_player.subprocess.run", side_effect=subprocess.TimeoutExpired(["player"], 90))
    def test_run_propagates_process_timeout(self, process):
        with self.assertRaises(subprocess.TimeoutExpired):
            run(["player", "--smoke-project", "project"])
        process.assert_called_once()


if __name__ == "__main__":
    unittest.main()

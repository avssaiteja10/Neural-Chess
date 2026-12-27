import re
import unittest

from src.training.eta import (
    estimated_finish_clock,
    format_duration,
    format_progress_eta,
)


class EtaTests(unittest.TestCase):
    def test_format_duration(self):
        self.assertEqual(format_duration(42), "42s")
        self.assertEqual(format_duration(185), "3m 05s")
        self.assertEqual(format_duration(3852), "1h 04m 12s")
        self.assertEqual(format_duration(-5), "0s")

    def test_finish_clock_format(self):
        self.assertRegex(estimated_finish_clock(90), r"^\d\d:\d\d:\d\d$")

    def test_progress_eta(self):
        self.assertIn("estimating", format_progress_eta(10, 0, 100))
        text = format_progress_eta(60, 50, 100)
        self.assertIn("elapsed=1m 00s", text)
        self.assertIn("ETA=1m 00s", text)
        self.assertTrue(re.search(r"est\. done \d\d:\d\d:\d\d", text))
        self.assertIn("ETA=0s", format_progress_eta(60, 100, 100))


if __name__ == "__main__":
    unittest.main()

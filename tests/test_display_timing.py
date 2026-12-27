import unittest

from src.gui.display_timing import (
    DEFAULT_REFRESH_RATE_HZ,
    normalize_refresh_rate,
    refresh_interval_ms,
)


class DisplayTimingTests(unittest.TestCase):
    def test_invalid_reports_use_safe_60hz_default(self):
        for value in (None, 0, -1, float("nan"), float("inf"), 12, 501):
            with self.subTest(value=value):
                self.assertEqual(normalize_refresh_rate(value), DEFAULT_REFRESH_RATE_HZ)
                self.assertEqual(refresh_interval_ms(value), 17)

    def test_supported_refresh_rates_map_to_nearest_millisecond(self):
        self.assertEqual(refresh_interval_ms(60), 17)
        self.assertEqual(refresh_interval_ms(120), 8)
        self.assertEqual(refresh_interval_ms(144), 7)
        self.assertEqual(refresh_interval_ms(240), 4)
        self.assertEqual(refresh_interval_ms(360), 3)
        self.assertEqual(refresh_interval_ms(480), 2)
        self.assertEqual(refresh_interval_ms(23.976), 42)

    def test_fractional_refresh_rate_is_preserved(self):
        self.assertAlmostEqual(normalize_refresh_rate(143.97), 143.97)
        self.assertEqual(refresh_interval_ms(143.97), 7)

    def test_refresh_interval_never_zero(self):
        self.assertGreaterEqual(refresh_interval_ms(360), 1)


if __name__ == "__main__":
    unittest.main()

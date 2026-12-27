import unittest

from src.chess_core.time_control import (
    TIME_CONTROL_PRESETS,
    ai_think_budget,
    format_clock,
)


class TimeControlTests(unittest.TestCase):
    def test_popular_presets_are_available(self):
        self.assertEqual(TIME_CONTROL_PRESETS["Bullet · 1+0"], (60, 0))
        self.assertEqual(TIME_CONTROL_PRESETS["Blitz · 5+3"], (300, 3))
        self.assertEqual(TIME_CONTROL_PRESETS["Rapid · 15+10"], (900, 10))

    def test_clock_format(self):
        self.assertEqual(format_clock(300, True), "05:00")
        self.assertEqual(format_clock(61.1, True), "01:02")
        self.assertEqual(format_clock(3661, True), "1:01:01")
        self.assertEqual(format_clock(0, False), "∞")

    def test_ai_budget_is_bounded_and_respects_remaining_time(self):
        for level in range(1, 11):
            self.assertGreater(ai_think_budget(level), 0)
            self.assertLessEqual(ai_think_budget(level), 10.0)
            self.assertLessEqual(ai_think_budget(level, 0.5), 0.5)
            self.assertLessEqual(ai_think_budget(level, 0.5, self_play=True), 0.5)

    def test_higher_levels_receive_larger_untimed_budget(self):
        self.assertLess(ai_think_budget(1), ai_think_budget(10))

    def test_self_play_receives_more_time_than_human_vs_ai(self):
        for level in range(1, 11):
            self.assertGreater(
                ai_think_budget(level, self_play=True),
                ai_think_budget(level),
            )

    def test_self_play_uses_more_of_a_timed_clock_but_preserves_a_reserve(self):
        self_play = ai_think_budget(10, 60, self_play=True)
        standard = ai_think_budget(10, 60)
        self.assertGreater(self_play, standard)
        self.assertLess(self_play, 60)

    def test_invalid_level_is_rejected(self):
        with self.assertRaises(ValueError):
            ai_think_budget(0)
        with self.assertRaises(ValueError):
            ai_think_budget(11)


if __name__ == "__main__":
    unittest.main()

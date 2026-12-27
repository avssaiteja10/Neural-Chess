import unittest

from src.chess_core.time_control import ai_think_budget


class TimeBudgetEfficiencyTests(unittest.TestCase):
    def test_hard_positions_receive_more_time_than_quiet_positions(self):
        quiet = ai_think_budget(8, legal_moves=8)
        complex_position = ai_think_budget(8, legal_moves=35, in_check=True)
        self.assertGreater(complex_position, quiet)

    def test_endgame_and_increment_are_considered(self):
        without_increment = ai_think_budget(
            8, 120, self_play=True, move_number=36, endgame=True
        )
        with_increment = ai_think_budget(
            8, 120, self_play=True, increment_seconds=5,
            move_number=36, endgame=True
        )
        self.assertGreater(with_increment, without_increment)

    def test_timed_budget_preserves_clock_reserve(self):
        budget = ai_think_budget(
            10, 30, self_play=True, increment_seconds=2,
            move_number=18, legal_moves=32
        )
        self.assertGreater(budget, 0)
        self.assertLess(budget, 30 * 0.85)

    def test_allocation_never_exceeds_remaining_clock(self):
        for remaining in (0.01, 0.1, 0.5, 1, 5, 30, 300):
            for level in range(1, 11):
                value = ai_think_budget(
                    level, remaining, self_play=True,
                    increment_seconds=3, move_number=24,
                    legal_moves=30, in_check=True
                )
                self.assertGreater(value, 0)
                self.assertLessEqual(value, remaining)

    def test_higher_level_gets_a_larger_untimed_cap(self):
        self.assertGreater(ai_think_budget(10), ai_think_budget(3))


if __name__ == "__main__":
    unittest.main()

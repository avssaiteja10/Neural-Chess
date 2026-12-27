import unittest

from src.gui.evaluation_format import format_stockfish_score


class StockfishScoreFormatTests(unittest.TestCase):
    def test_positive_white_advantage(self):
        self.assertEqual(format_stockfish_score(120), "+1.2")

    def test_negative_black_advantage(self):
        self.assertEqual(format_stockfish_score(-200), "-2.0")

    def test_equal_position(self):
        self.assertEqual(format_stockfish_score(0), "0.0")
        self.assertEqual(format_stockfish_score(1), "+0.0")

    def test_white_mate_distance(self):
        self.assertEqual(format_stockfish_score(10005), "M5")
        self.assertEqual(format_stockfish_score(10001), "M1")

    def test_black_mate_distance(self):
        self.assertEqual(format_stockfish_score(-10003), "-M3")
        self.assertEqual(format_stockfish_score(-10001), "-M1")

    def test_zero_distance_mate_is_not_shown_as_m0(self):
        self.assertEqual(format_stockfish_score(10000), "MATE")
        self.assertEqual(format_stockfish_score(-10000), "MATE")


if __name__ == "__main__":
    unittest.main()

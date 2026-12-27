"""Formatting for White-perspective Stockfish centipawn/mate scores."""


def format_stockfish_score(raw_score: int) -> str:
    """Format centipawns as signed pawns and mate scores as M5/-M3.

    Stockfish mate scores are encoded by the review worker as +/- (10000 + N),
    where N is the distance in moves to mate from the side-to-move perspective.
    Positive values favour White; negative values favour Black.
    """
    value = int(raw_score)
    if value >= 10000:
        distance = value - 10000
        return f"M{distance}" if distance else "MATE"
    if value <= -10000:
        distance = abs(value) - 10000
        return f"-M{distance}" if distance else "MATE"
    if abs(value) < 1:
        return "0.0"
    return f"{value / 100:+.1f}"

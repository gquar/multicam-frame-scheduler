from pathlib import Path

from decisions import choose, random_trace

DECISIONS = Path(__file__).parents[1] / "tests" / "data" / "decisions.txt"


def test_the_saved_decisions_are_up_to_date():
    """If this fails, the rules changed. Change the C++ ones too, then run decisions.py."""
    lines = DECISIONS.read_text().splitlines()
    assert all(python == saved for python, saved in map(choose, lines))
    assert random_trace() == DECISIONS.read_text()

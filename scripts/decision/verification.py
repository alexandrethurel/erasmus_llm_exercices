# scripts/analyze/verification.py

"""
Verifies the format and logic of the generated robot path.
"""

from typing import List, Tuple

def verify_decision_output(path: List[Tuple[int, int]]) -> bool:
    """
    Verifies that the path is valid: no duplicates, coordinates in bounds, etc.

    Args:
        path (list[tuple[int, int]]): Robot path.

    Returns:
        bool: True if the path is valid, False otherwise.
    """
    if not path or not isinstance(path, list):
        return False

    seen = set()
    for x, y in path:
        if not (0 <= x <= 9 and 0 <= y <= 9):
            return False
        if (x, y) in seen:
            return False
        seen.add((x, y))

    return True
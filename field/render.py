# field/render.py

"""Module to render the game field in the terminal."""

from typing import List


def render_field(grid: List[List[str]]):
    """
    Renders the 2D grid in the terminal.

    Args:
        grid (list[list[str]]): The game field
    """
    print("\\n🗺️ Field:")
    for row in grid:
        print(" ".join(row))
    print()
# field/initialization.py

"""Module to initialize the game field with a robot and random objects."""

import random
from typing import List

def initialize_field(grid_size=10) -> List[List[str]]:
    """
    Initializes a grid with a robot and random objects.

    Args:
        grid_size (int): Size of the grid (default: 10)

    Returns:
        list[list[str]]: 2D grid with robot (🤖) and objects (📦, 🚪, 🟥, 🔵, 🪑)
    """
    grid = [["⬜" for _ in range(grid_size)] for _ in range(grid_size)]

    # Place robot
    robot_x, robot_y = random.randint(0, grid_size - 1), random.randint(0, grid_size - 1)
    grid[robot_y][robot_x] = "🤖"

    # Place random objects with emojis
    objects = ["📦", "🚪", "🟥", "🔵", "🪑"]  # box, door, red square, blue circle, chair
    placed = 0
    while placed < len(objects):
        x, y = random.randint(0, grid_size - 1), random.randint(0, grid_size - 1)
        if grid[y][x] == "⬜":
            grid[y][x] = objects[placed]
            placed += 1

    return grid

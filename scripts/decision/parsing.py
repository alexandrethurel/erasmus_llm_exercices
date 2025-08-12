# scripts/decision/parsing.py
"""
Parses the LLM output from the decision chain into a usable Python list.
"""

import json
from typing import List, Tuple

def parse_decision_output(output: str) -> List[Tuple[int, int]]:
    """
    Parses the model's output into a list of (x, y) tuples.

    Args:
        output (str): Raw string output from the model.

    Returns:
        list[tuple[int, int]]: List of coordinates.

    Raises:
        ValueError: If the output is not a valid JSON list of coordinate pairs.
    """
    try:
        print(output.content)
        parsed = json.loads(output.content)
        if (
            isinstance(parsed, list)
            and all(isinstance(p, list) and len(p) == 2 for p in parsed)
        ):
            return [tuple(p) for p in parsed]
        else:
            raise ValueError("Parsed content is not a valid list of [x, y] positions.")
    except json.JSONDecodeError:
        raise ValueError(f"Could not parse model output as JSON: {output}")
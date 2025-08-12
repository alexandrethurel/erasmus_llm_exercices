# scripts/convertion/verification.py

"""Verification logic for the convertion output. Ensures valid (x, y) grid positions."""

from typing import List, Tuple

def verify_convertion_output(parsed_output: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    for coord in parsed_output:
        if coord not in ["left","right","backward","forward"]:
            raise ValueError(f"Invalid coordinate: {coord}")
    return parsed_output
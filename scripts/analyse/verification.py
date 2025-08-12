# scripts/analyze/verification.py

"""
Verification rules to validate the format and logic of the analysis output.
"""

def verify_analysis_output(data: dict) -> bool:
    """
    Verifies the structure of the parsed analysis data.

    Args:
        data (dict): Parsed output from analyse step.

    Returns:
        bool: True if valid, False otherwise.
    """
    if "robot" not in data or not isinstance(data["robot"], list):
        return False
    if "objects" not in data or not isinstance(data["objects"], dict):
        return False

    if len(data["robot"]) != 2 or not all(isinstance(i, int) for i in data["robot"]):
        return False

    for key, val in data["objects"].items():
        if not isinstance(val, list) or len(val) != 2 or not all(isinstance(i, int) for i in val):
            return False

    return True

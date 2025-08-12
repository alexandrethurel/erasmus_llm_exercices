# scripts/analyze/parsing.py
"""
Parses the output of the analyse chain into a proper Python dictionary.
"""

import json
from typing import Union


def parse_analysis_output(output: Union[str, dict, object]) -> dict:
    """
    Parses the LLM output from analyse step into structured data.

    Args:
        output (Union[str, dict, object]): Raw string output from the LLM,
            may be a dict, a plain string, or an object with `.content`.

    Returns:
        dict: Dictionary with robot and objects positions.

    Raises:
        ValueError: If parsing fails or required keys are missing.
    """
    # 1️⃣ Extract content
    if hasattr(output, "content"):
        raw = output.content
    elif isinstance(output, dict):
        return output  # Already structured
    else:
        raw = str(output)

    # 2️⃣ Clean markdown fences (```json ... ```)
    raw = raw.strip()
    if raw.startswith("```"):
        raw = "\n".join(line for line in raw.splitlines() if not line.strip().startswith("```"))

    # 3️⃣ Attempt JSON parsing
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # Try extracting JSON substring
        try:
            start = raw.index("{")
            end = raw.rindex("}") + 1
            parsed = json.loads(raw[start:end])
        except (ValueError, json.JSONDecodeError) as e:
            raise ValueError(f"Invalid JSON format in analysis output: {e}")

    # 4️⃣ Validate structure
    if not isinstance(parsed, dict):
        raise ValueError(f"Parsed output is not a dictionary: {parsed}")

    if "robot" not in parsed or "objects" not in parsed:
        raise ValueError(f"Missing required keys in parsed output: {parsed}")

    return parsed

#scripts/convertion/prompt.py
"""
This module contains the prompt template for converting a path into robot-friendly movement instructions.
It uses LangChain's PromptTemplate to define the structure of the prompt.
""" 

import ast
from typing import List, Tuple

def parse_convertion_output(output: str) -> List[Tuple[int, int]]:
    """
    Parses the stringified path into a list of (x, y) positions.
    """
    try:
        return ast.literal_eval(output.strip())
    except Exception as e:
        raise ValueError(f"Failed to parse path output: {output}") from e
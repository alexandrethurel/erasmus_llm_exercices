# scripts/convertion/prompt.py
"""
This module contains the prompt template for converting a path into robot-friendly movement instructions.
It uses LangChain's PromptTemplate to define the structure of the prompt.
"""

from langchain_core.prompts import PromptTemplate

CONVERTION_PROMPT = PromptTemplate.from_template("""
You are a compiler from a robot path to primitive moves.

The input path is a list of coordinates: {path}
Grid: 10x10, (0,0) is top-left, x→right, y→down.

Map each step (between consecutive points) to EXACT tokens:
- (x+1, y)  → "right"
- (x-1, y)  → "left"
- (x, y+1)  → "backward"
- (x, y-1)  → "forward"

Output rules (very strict):
- Return ONLY a JSON array of strings, e.g. ["left","forward"].
- Use double quotes, lowercase, no extra text, no markdown, no code fences.
- If the path has 0 or 1 point → return [].
- If a step is not adjacent (Manhattan distance ≠ 1) → return [].

Examples:
Path: [[8,9],[8,8],[7,8],[6,8],[6,7]]
→ ["forward","left","left","forward"]

Path: [(2,2),(3,2),(3,3),(3,2)]
→ ["right","backward","forward"]

Path: [[0,0],[0,1],[0,2]]
→ ["backward","backward"]

Now convert the given path:
{path}
""")
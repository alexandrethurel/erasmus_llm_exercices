# scripts/analyze/prompt.py
"""
This module contains the prompt template for analyzing natural language commands
into structured robot actions. It uses LangChain's PromptTemplate to define
the structure of the prompt.
"""

from langchain_core.prompts import PromptTemplate

ANALYSE_PROMPT = PromptTemplate.from_template("""
You are a robot field analyzer. Your goal is to extract from a 10x10 field:

- The robot's position (🤖)
- The positions of each object (📦, 🚪, etc.)

Field:
{grid}

Return a valid JSON object with:
{{
  'robot': [x, y],
  'objects': {{
    '📦': [x, y],
    '🚪': [x, y],
    ...
  }}
}}

Do not explain, just return the JSON.
Coordinate format is (x,y) with (0,0) at the top-left. Count emojis column-wise first.
""")

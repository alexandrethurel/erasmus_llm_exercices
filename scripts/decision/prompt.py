# scripts/decision/prompt.py
"""
Prompt template for generating robot path based on user instruction and positions.
"""

from langchain_core.prompts import ChatPromptTemplate

DECISION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a path planner for a robot on a 10x10 grid.\n"
        "Given the robot's position, object positions, and a user instruction,\n"
        "return a JSON list of (x, y) coordinates starting from the robot.\n"
        "Only return the list. No text.\n\n"
        "Example:\n"
        "Instruction: 'Go to the box.'\n"
        "Positions:\n"
        "{{ 'robot': [8, 9], 'objects': {{'📦': [6, 8]}} }}\n"
        "→ [[8, 9], [7, 9], [6, 9], [6, 8]]"
    )),
    ("human", (
        "Instruction:\n"
        "{user_request}\n\n"
        "Positions:\n"
        "{positions}\n\n"
        "Return the list of (x, y) coordinates."
    ))
])

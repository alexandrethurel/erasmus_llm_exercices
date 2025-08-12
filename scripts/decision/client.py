# scripts/decision/client.py

"""
LangChain chain to decide the robot path based on user intent and analyzed positions.
"""

import os
from langchain.chat_models import ChatOpenAI
from langchain_core.runnables import RunnableSequence
from scripts.decision.prompt import DECISION_PROMPT
from scripts.decision.parsing import parse_decision_output
from scripts.decision.verification import verify_decision_output

# LLM configuration
llm = ChatOpenAI(
    model="google/gemini-2.5-flash",
    temperature=0,
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    timeout=10,
)

# Sequence: (user_request + analysis) -> prompt -> LLM -> parse -> verify
decision_chain = RunnableSequence(
    DECISION_PROMPT, 
    llm,             
    parse_decision_output, 
    lambda output: output if verify_decision_output(output) else ValueError("Invalid decision output format")
)
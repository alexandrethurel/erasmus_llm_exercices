# scripts/decision/client.py

"""Client module for executing the LLM chain in this stage using LangChain."""

import os
from langchain.chat_models import ChatOpenAI
from langchain_core.runnables import RunnableSequence
from scripts.analyse.prompt import ANALYSE_PROMPT
from scripts.analyse.parsing import parse_analysis_output
from scripts.analyse.verification import verify_analysis_output
from dotenv import load_dotenv

load_dotenv()

# LLM configuration
llm = ChatOpenAI(
    model="google/gemini-2.5-flash",
    temperature=0,
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    timeout=10,
)

# Sequence: field -> prompt -> llm -> parse -> verify
analyse_chain = RunnableSequence(
    ANALYSE_PROMPT,    
    llm,               
    parse_analysis_output,  
    lambda output: output if verify_analysis_output(output) else ValueError("Invalid output structure")
)
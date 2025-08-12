# scripts/convertion/client.py

"""Client module for executing the LLM chain in this stage using LangChain."""

from langchain_core.runnables import RunnableSequence
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from .prompt import CONVERTION_PROMPT
from .parsing import parse_convertion_output
from .verification import verify_convertion_output
from langchain.chat_models import ChatOpenAI
import os

llm = ChatOpenAI(
    model="google/gemini-2.5-flash",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0,
    timeout=10,
)

convertion_chain = RunnableSequence(
    CONVERTION_PROMPT,
    llm,
    StrOutputParser(),
    (lambda x: verify_convertion_output(parse_convertion_output(x)))
)

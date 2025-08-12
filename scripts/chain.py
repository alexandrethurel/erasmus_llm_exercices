# scripts/chain.py

"""Main chain that orchestrates the multi-step process: from text command, analysis, decision, and conversion."""

from scripts.analyse.client import analyse_chain 
from scripts.decision.client import decision_chain 
from scripts.convertion.client import convertion_chain 
from dotenv import load_dotenv

load_dotenv()

def full_chain(user_request: str, grid: list[list[str]]) -> list[str]:
    """
    Executes the full LangChain pipeline from user request and grid
    to final robot movement instructions.

    Args:
        user_request (str): The transcribed instruction from the user.
        grid (list[list[str]]): The game field with robot and objects.

    Returns:
        list[str]: List of robot movement instructions (e.g., ["left", "forward", ...]).
    """
    # 1. Analyse — deduce positions from user request and grid
    analysed_steps = analyse_chain.invoke({
        "user_request": user_request,
        "grid": grid
    })

    # 2. Decision — compute path to follow based on analysis
    path = decision_chain.invoke({
        "user_request": user_request,
        "positions": analysed_steps
    })

    # 3. Convertion — translate path into instructions
    instructions = convertion_chain.invoke({"path": path})

    return instructions
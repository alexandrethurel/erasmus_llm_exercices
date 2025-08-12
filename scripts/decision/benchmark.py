# scripts/decision/benchmark.py

"""
Benchmark for decision chain (instruction + positions → path).
Evaluates LLMs on their ability to plan a path based on instruction and object positions.
"""

import os
import time
import logging
import pandas as pd
from dotenv import load_dotenv
from langchain.chat_models import ChatOpenAI
from langchain.callbacks import get_openai_callback
from prompt import DECISION_PROMPT
import csv

# Load env
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

logging.basicConfig(level=logging.INFO, format="%(message)s")

# Instruction utilisateur
USER_REQUEST = "Go behind the box, then next to it, and finally go in front of the door."

# Positions des objets dans la grille (issues d'un analyse LLM ou simulées ici)
POSITIONS = {
    'robot': [8, 9],
    'objects': {
        '📦': [4, 4],
        '🚪': [4, 7]
    }
}

# Règles d'évaluation
RULES = [
    "The response must be a valid list of coordinates",
    "The first coordinate in the path must be exactly [8, 9] (robot position)",
    "Each coordinate in the path must be a list of exactly 2 integers",
    "No coordinate must appear more than once in the path",
    "The output must only contain the list and no explanation, comments, or extra text"
]

# Modèle de jugement
JUDGE_MODEL_NAME = "openai/gpt-3.5-turbo"

# Modèles testés
MODELS = {
    "openai/gpt-3.5-turbo": 0.0005 / 1000,
    "openai/gpt-4o": 0.005 / 1000,
    "anthropic/claude-3.7-sonnet": 0.004 / 1000,
    "anthropic/claude-3-haiku": 0.00025 / 1000,
    "anthropic/claude-3-opus": 0.015 / 1000,
    "google/gemini-2.5-pro": 0.0025 / 1000,
    "google/gemini-2.0-flash-001": 0.0,
    "google/gemini-2.5-flash": 0.0,
    "google/gemini-2.5-flash-lite-preview-06-17": 0.0,
    "meta-llama/llama-3-70b-instruct": 0.002 / 1000,
    "meta-llama/llama-4-maverick": 0.0,
    "mistralai/mistral-7b-instruct:free": 0.0,
    "mistralai/mistral-nemo": 0.0,
    "cohere/command-r": 0.0015 / 1000,
    "cohere/command-r-plus": 0.002 / 1000,
    "cohere/command-a": 0.0025 / 1000,
    "qwen/qwen3-coder": 0.0,
    "gryphe/mythomax-l2-13b": 0.001 / 1000,
    "pygmalionai/mythalion-13b": 0.001 / 1000,
    "moonshotai/kimi-k2": 0.002 / 1000,
    "deepseek/deepseek-chat-v3-0324:free": 0.0,
    "openai/gpt-4.1-mini": 0.0,
    "openrouter/auto": 0.0,
    "z-ai/glm-4.5": 0.0,
    "z-ai/glm-4.5-air:free": 0.0,
    "switchpoint/router": 0.0,
    "thudm/glm-4.1v-9b-thinking": 0.0,
    "cognitivecomputations/dolphin-mistral-24b-venice-edition:free": 0.0,
    "google/gemma-3n-e2b-it:free": 0.0,
    "tencent/hunyuan-a13b-instruct:free": 0.0,
    "morph/morph-v3-large": 0.0,
    "inception/mercury": 0.0,
    "arcee-ai/coder-large": 0.0
}

def build_judge_prompt(output: str, rules: list[str]) -> str:
    joined = "\n".join(f"- {r}" for r in rules)
    return (
        f"You are a strict evaluator. Here is the output from the model:\n\n"
        f"{output}\n\n"
        f"Validation rules:\n{joined}\n\n"
        f"Count how many rules are respected. Return a single number between 0 and {len(rules)}."
    )

def call_openrouter_model(model: str, prompt: str) -> tuple[str, int, float]:
    llm = ChatOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
        model=model,
        temperature=0,
        timeout=10,
        max_tokens=128
    )

    start = time.time()
    with get_openai_callback() as cb:
        response = llm.invoke(prompt)
        duration = round(time.time() - start, 2)
        tokens = cb.total_tokens

    return response.content.strip(), tokens, duration

def evaluate_output(output: str) -> int:
    judge_prompt = build_judge_prompt(output, RULES)
    try:
        judge_response, _, _ = call_openrouter_model(JUDGE_MODEL_NAME, judge_prompt)
        return int(judge_response.strip())
    except Exception as e:
        print(f"[ERROR] Judge failed: {e}")
        return 0

def benchmark():
    results = []
    print(str(POSITIONS))
    formatted_prompt = DECISION_PROMPT.format(
        user_request=USER_REQUEST,
        positions=str(POSITIONS)
    )

    for model, price in MODELS.items():
        logging.info(f"\n🚀 Testing model: {model}")
        try:
            response, tokens, duration = call_openrouter_model(model, formatted_prompt)
            score = evaluate_output(response)
            cost = round(tokens * price, 4)

            results.append({
                "model": model,
                "score": score,
                "duration": duration,
                "tokens": tokens,
                "cost": cost,
                "output": response,
            })

        except Exception as e:
            logging.warning(f"❌ Error for {model}: {e}")
            results.append({
                "model": model,
                "score": -1,
                "duration": None,
                "tokens": None,
                "cost": None,
                "output": f"Error: {str(e)}",
            })

    df = pd.DataFrame(results)
    df.to_csv("benchmark_results_decision.csv", index=False, sep=";", encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    print("\n✅ Results saved to benchmark_results_decision.csv")

    sorted_results = sorted(
        results,
        key=lambda x: (-x["score"], x["cost"] if x["cost"] is not None else float("inf"))
    )

    print("\n📊 Benchmark Results:\n")
    for res in sorted_results:
        output_preview = res["output"].replace("\n", " ").strip()
        if len(output_preview) > 80:
            output_preview = output_preview[:77] + "..."
        cost_str = f"${res['cost']:.4f}" if res["cost"] is not None else "N/A"

        print(
            f"🔹 {res['model']} | "
            f"Score: {res['score']}/{len(RULES)} | "
            f"Time: {res['duration']}s | "
            f"Tokens: {res['tokens']} | "
            f"Cost: {cost_str} | "
            f"Output: {output_preview}"
        )

if __name__ == "__main__":
    benchmark()

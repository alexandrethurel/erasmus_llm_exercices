# scripts/benchmark_template.py
"""
This script benchmarks various language models using OpenRouter API.
It evaluates their performance based on a set of rules and measures cost, quality, and speed.
"""

import os
import time
import logging
import pandas as pd
from langchain.chat_models import ChatOpenAI
from langchain.callbacks import get_openai_callback
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# Logger configuration
logging.basicConfig(level=logging.INFO, format="%(message)s")

# Unified model dictionary: model_name -> price per token ($)
MODELS = {
    "openai/gpt-3.5-turbo": 0.0005 / 1000,
    "openai/gpt-4o": 0.005 / 1000,
    "anthropic/claude-3-sonnet": 0.003 / 1000,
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
    "deepseek-ai/deepseek-v3-0324": 0.0,
    "deepseek-ai/deepseek-r1-0528": 0.0,
    "moonshotai/kimi-k2": 0.002 / 1000,
    "tiiuae/falcon-180b-chat": 0.002 / 1000,
    "openrouter/cinematika-7b": 0.001 / 1000,
    "deepseek/deepseek-chat-v3-0324:free": 0.0,
    "deepseek-ai/deepseek-r1-0528:free": 0.0,
    "openai/gpt-4.1-mini": 0.0,
    "recursal/eagle-7b": 0.0,
    "openrouter/auto": 0.0,
    "openrouter/horizon-alpha": 0.0,
    "z-ai/glm-4.5": 0.0,
    "z-ai/glm-4.5-air:free": 0.0,
    "switchpoint/router": 0.0,
    "thudm/glm-4.1v-9b-thinking": 0.0,
    "cognitivecomputations/dolphin-mistral-24b-venice-edition:free": 0.0,
    "google/gemma-3n-e2b-it:free": 0.0,
    "tencent/hunyuan-a13b-instruct:free": 0.0,
    "morph/morph-v3-large": 0.0,
    "inception/mercury": 0.0,
    "01-ai/yi-1.5-34b-chat": 0.0,
    "arcee-ai/coder-large": 0.0
}

# Evaluation rules
RULES = [
    "Output must be a valid JSON dictionary",
    "'a' must not appear in the output",
    "'c' must not appear in the output",
    "'f' must not appear in the output",
    "'i' must not appear in the output",
    "'g' must be present with value 11",
    "'b' must be present with value 9",
    "'d' must be present with value 7",
    "'e' must be present with value 5",
    "'h' must be present with value 3",
    "Pairs must be sorted by descending value",
    "No text or explanation should precede or follow the dictionary"
]

# Prompt to test
BASE_PROMPT = (
    "Here is a dictionary of integers: {'a': 4, 'b': 9, 'c': 2, 'd': 7, 'e': 5, 'f': 8, 'g': 11, 'h': 3, 'i': 10}. "
    "Filter only the pairs where the value is odd. "
    "Sort them in descending order. "
    "Return a valid JSON dictionary with only those pairs, with no explanation or extra text."
)

# Evaluation model
JUDGE_MODEL_NAME = "google/gemini-2.5-flash"

def build_judge_prompt(generated_answer: str, rules: list[str]) -> str:
    joined_rules = "\\n".join(f"- {r}" for r in rules)
    return (
        f"You are a strict evaluator. Here's the model output:\\n\\n"
        f"{generated_answer}\\n\\n"
        f"The rules to follow are:\\n{joined_rules}\\n\\n"
        f"Count how many rules are respected. Respond with a single integer between 0 and {len(rules)}.\\n"
        f"No explanation, just the number.\\n"
        f"Example response: 2 or 3 or 0"
    )

def call_openrouter_model(model_name: str, prompt: str) -> tuple[str, int, float]:
    llm = ChatOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
        model=model_name,
        temperature=0,
        timeout=10,
        max_tokens=256,
    )

    start = time.time()
    with get_openai_callback() as cb:
        response = llm.invoke(prompt)
        duration = round(time.time() - start, 2)
        tokens_total = cb.total_tokens

    return response.content.strip(), tokens_total, duration

def evaluate_output(output: str) -> int:
    judge_prompt = build_judge_prompt(output, RULES)
    if judge_prompt.strip():
        judge_response, _, _ = call_openrouter_model(JUDGE_MODEL_NAME, judge_prompt)
    else:
        return 0
    try:
        return int(judge_response.strip())
    except ValueError:
        print(f"[ERROR] Judge response is not a valid integer: {judge_response}")
        return 0

def benchmark():
    results = []

    for model, price in MODELS.items():
        logging.info(f"\\n🔍 Testing model: {model}")
        try:
            response, tokens, duration = call_openrouter_model(model, BASE_PROMPT)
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

    # Save to CSV
    df = pd.DataFrame(results)
    df.to_csv("benchmark_results.csv", index=False)
    print("\\n✅ Results saved to benchmark_results.csv")

    # Print summary
    sorted_results = sorted(
        results,
        key=lambda x: (-x["score"], x["cost"] if x["cost"] is not None else float("inf"))
    )

    print("\\n📊 Benchmark Results:\\n")
    for res in sorted_results:
        output_preview = res["output"].replace("\\n", " ").strip()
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
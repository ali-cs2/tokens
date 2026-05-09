import os
import tiktoken
from pydantic import BaseModel
from typing import Dict, Optional
import anthropic

# Model catalogs
MODELS = {
    "claude-opus-4-6": {"provider": "anthropic", "input": 5.00, "output": 25.00},
    "claude-sonnet-4-6": {"provider": "anthropic", "input": 3.00, "output": 15.00},
    "claude-haiku-4-5-20251001": {"provider": "anthropic", "input": 1.00, "output": 5.00},
    "gpt-4o": {"provider": "openai", "input": 2.50, "output": 10.00},
    "gpt-4.1": {"provider": "openai", "input": 2.00, "output": 8.00},
    "gpt-4.1-mini": {"provider": "openai", "input": 0.40, "output": 1.60},
    "gpt-4.1-nano": {"provider": "openai", "input": 0.10, "output": 0.40},
    "deepseek-v4-flash": {"provider": "deepseek", "input": 0.14, "output": 0.28},
    "deepseek-v4-pro": {"provider": "deepseek", "input": 1.74, "output": 3.48},
}

def get_models():
    models_list = []
    for model_id, config in MODELS.items():
        models_list.append({
            "model_id": model_id,
            "provider": config["provider"],
            "input_price_per_million": config["input"],
            "output_price_per_million": config["output"]
        })
    return {"models": models_list}

def calculate_cost(input_tokens: int, output_tokens: int, model_id: str) -> Dict:
    model_config = MODELS.get(model_id)
    if not model_config:
        raise ValueError(f"Unsupported model: {model_id}")

    input_price = model_config["input"]
    output_price = model_config["output"]

    input_cost = (input_tokens / 1_000_000) * input_price
    output_cost = (output_tokens / 1_000_000) * output_price
    total_cost = input_cost + output_cost

    return {
        "input_cost_usd": round(input_cost, 6),
        "output_cost_usd": round(output_cost, 6),
        "total_cost_usd": round(total_cost, 6),
        "cost_per_1000_requests_usd": round(total_cost * 1000, 2)
    }

def count_tokens_anthropic(text: str, model_id: str) -> Dict:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    estimated = False

    if not api_key:
        return count_tokens_tiktoken(text, estimated=True)

    client = anthropic.Anthropic(api_key=api_key, max_retries=0) # 0 retries for fast failure on serverless

    try:
        # Note: messages.count_tokens expects a dictionary for messages, not just a string, and requires model parameter
        # using the 10 second timeout limitation
        response = client.messages.count_tokens(
            model=model_id,
            messages=[{"role": "user", "content": text}],
            timeout=8.0 # Leave some overhead for the 10s serverless limit
        )
        return {"tokens": response.input_tokens, "estimated": estimated}
    except Exception as e:
        # If any error happens (e.g. invalid key, timeout), fallback to tiktoken
        return count_tokens_tiktoken(text, estimated=True)

def count_tokens_tiktoken(text: str, estimated: bool = False) -> Dict:
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        token_count = len(encoding.encode(text))
        return {"tokens": token_count, "estimated": estimated}
    except Exception as e:
        # In case of any encoding issue
        return {"tokens": 0, "estimated": estimated}

def calculate_for_model(text: str, model_id: str, output_tokens: int) -> Dict:
    if model_id not in MODELS:
        raise ValueError(f"Model {model_id} is not supported.")

    provider = MODELS[model_id]["provider"]

    if provider == "anthropic":
        token_result = count_tokens_anthropic(text, model_id)
    else:
        # For OpenAI and Deepseek use tiktoken
        token_result = count_tokens_tiktoken(text)

    input_tokens = token_result["tokens"]
    estimated = token_result["estimated"]

    costs = calculate_cost(input_tokens, output_tokens, model_id)

    return {
        "model_id": model_id,
        "provider": provider,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_cost_usd": costs["input_cost_usd"],
        "output_cost_usd": costs["output_cost_usd"],
        "total_cost_usd": costs["total_cost_usd"],
        "cost_per_1000_requests_usd": costs["cost_per_1000_requests_usd"],
        "token_count_estimated": estimated
    }

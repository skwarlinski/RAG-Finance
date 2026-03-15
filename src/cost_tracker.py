from typing import Dict
from datetime import datetime

# Pricing per 1M tokens (USD) as of 2024
PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o":      {"input": 2.50, "output": 10.00},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
}


class CostTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.queries = []
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0
        self.total_queries = 0

    def add_query(self, input_tokens: int, output_tokens: int, model: str = "gpt-4o-mini"):
        pricing = PRICING.get(model, PRICING["gpt-4o-mini"])
        cost = (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_cost += cost
        self.total_queries += 1

        self.queries.append({
            "timestamp": datetime.now().isoformat(),
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost
        })

    def get_summary(self) -> Dict:
        return {
            "total_queries": self.total_queries,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost": self.total_cost,
            "avg_cost_per_query": self.total_cost / max(self.total_queries, 1),
            "queries": self.queries
        }

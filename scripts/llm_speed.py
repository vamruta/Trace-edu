"""Usage: python scripts/llm_speed.py   (per-call speed from logs/llm_calls.jsonl)"""
import json
from pathlib import Path

log = Path(__file__).resolve().parents[1] / "logs" / "llm_calls.jsonl"
print(f"{'call':>4} {'seconds':>8} {'input':>6} {'output':>6} {'out/s':>6}")
with open(log, encoding="utf-8") as f:
    for n, line in enumerate(f, 1):
        r = json.loads(line)
        print(f"{n:>4} {r['latency']:>8.1f} {r['prompt_tokens']:>6} {r['output_tokens']:>6} "
              f"{r['output_tokens'] / r['latency']:>6.1f}")

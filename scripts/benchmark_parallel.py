#!/usr/bin/env python3
"""Benchmark aggregate local-LLM throughput at several worker counts.

Run this only while no book job is processing. Ollama must be restarted
with OLLAMA_NUM_PARALLEL set to at least the largest worker count tested;
otherwise the server queues requests and the result measures queueing,
not parallel inference.

Example:
  PYTHONPATH=src python3 scripts/benchmark_parallel.py \
      --model qwen3:30b-a3b-instruct-2507-q4_K_M \
      --workers 8,16,24,32,48,64
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.llm import LocalLLM

PROMPTS = [
    "ధర్మం, కర్మ, భక్తి, జ్ఞానం అనే భావనలను సామాన్య పాఠకుడికి "
    "వివరంగా తెలుగులో వివరించండి. కనీసం 250 పదాలు రాయండి.",
    "భగవద్గీతలో కర్మయోగం గురించి వివరమైన తెలుగు వ్యాసం రాయండి. "
    "కనీసం 250 పదాలు రాయండి.",
    "మనస్సును నియంత్రించడం గురించి సులభమైన తెలుగులో వివరించండి. "
    "కనీసం 250 పదాలు రాయండి.",
    "ఆత్మ, శరీరం, పునర్జన్మ అనే భావనలను తెలుగులో వివరించండి. "
    "కనీసం 250 పదాలు రాయండి.",
]


def one_request(model: str, index: int) -> int:
    llm = LocalLLM("ollama", model, "http://127.0.0.1:11434",
                   timeout=900, retries=1)
    llm.generate(
        "You write clear Telugu explanations.",
        PROMPTS[index % len(PROMPTS)],
        temperature=0.1,
        max_tokens=400,
        context_tokens=8192,
    )
    return int(llm.last_stats.get("output_tokens") or 0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default="qwen3:30b-a3b-instruct-2507-q4_K_M")
    parser.add_argument("--workers", default="8,16,24,32,48,64")
    parser.add_argument("--requests-per-worker", type=int, default=2)
    args = parser.parse_args()

    worker_counts = [int(value) for value in args.workers.split(",")
                     if value.strip()]
    print(f"Model: {args.model}")
    print("Reminder: OLLAMA_NUM_PARALLEL must be at least "
          f"{max(worker_counts)} and Ollama must have been restarted.")
    for workers in worker_counts:
        requests = workers * args.requests_per_worker
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as executor:
            tokens = list(executor.map(
                lambda index: one_request(args.model, index),
                range(requests)))
        elapsed = time.monotonic() - started
        total = sum(tokens)
        print(f"workers={workers:2d} requests={requests:2d} "
              f"output_tokens={total:5d} elapsed={elapsed:6.1f}s "
              f"aggregate={total / elapsed:6.1f} tokens/sec")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Benchmark aggregate local-LLM throughput at several worker counts.

Run this only while no book job is processing. Ollama must be restarted
with OLLAMA_NUM_PARALLEL set to at least the largest worker count tested;
otherwise the server queues requests and the result measures queueing,
not parallel inference.

The default mode uses short Telugu prompts. That measures decode
throughput, but it can badly overstate real book speed: OCR-correction
and verse-generation prompts are much longer, so each parallel slot
carries a larger KV cache. Use --realistic to benchmark complete verse
tasks (pratipadartha -> tatparyam -> vivaranam -> bhavam, the same
prompts, caps and 8192-token context as a real run) and compare
verses/minute across worker counts.

Examples:
  PYTHONPATH=src python3 scripts/benchmark_parallel.py \
      --model qwen3:30b-a3b-instruct-2507-q4_K_M \
      --workers 8,16,24,32,48,64
  PYTHONPATH=src python3 scripts/benchmark_parallel.py --realistic \
      --model qwen3:30b-a3b-instruct-2507-q4_K_M \
      --workers 8,16,32,64 --requests-per-worker 1
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telugu_book.generation import generate_verse
from telugu_book.llm import LocalLLM
from telugu_book.models import Verse
from telugu_book.transliteration import devanagari_to_telugu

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

# Representative verses. Each task joins two of them (~160-180
# Devanagari chars, like a typical segment in a real book run) and
# tasks are rotated so parallel slots do not all send byte-identical
# prompts.
VERSES = [
    "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन । मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि ॥",
    "योगस्थः कुरु कर्माणि सङ्गं त्यक्त्वा धनञ्जय । सिद्ध्यसिद्ध्योः समो भूत्वा समत्वं योग उच्यते ॥",
    "नैनं छिन्दन्ति शस्त्राणि नैनं दहति पावकः । न चैनं क्लेदयन्त्यापो न शोषयति मारुतः ॥",
    "यदा यदा हि धर्मस्य ग्लानिर्भवति भारत । अभ्युत्थानमधर्मस्य तदात्मानं सृजाम्यहम् ॥",
    "मनुष्याणां सहस्रेषु कश्चिद्यतति सिद्धये । यततामपि सिद्धानां कश्चिन्मां वेत्ति तत्त्वतः ॥",
    "अहं सर्वस्य प्रभवो मत्तः सर्वं प्रवर्तते । इति मत्वा भजन्ते मां बुधा भावसमन्विताः ॥",
]


def _stats(llm: LocalLLM) -> tuple[int, int]:
    total = llm.total_stats
    return (int(total.get("prompt_tokens") or 0),
            int(total.get("output_tokens") or 0))


def one_request(model: str, index: int) -> tuple[int, int, bool]:
    """One short-prompt request; returns (prompt, output, ok)."""
    llm = LocalLLM("ollama", model, "http://127.0.0.1:11434",
                   timeout=900, retries=1)
    llm.generate(
        "You write clear Telugu explanations.",
        PROMPTS[index % len(PROMPTS)],
        temperature=0.1,
        max_tokens=400,
        context_tokens=8192,
    )
    prompt_tokens, output_tokens = _stats(llm)
    return prompt_tokens, output_tokens, True


def one_verse_task(model: str, index: int) -> tuple[int, int, bool]:
    """One complete realistic verse task, exactly as the pipeline runs it.

    A failed verse still reports the tokens it consumed, so a worker
    count that produces failures is not flattered by dropping them.
    """
    llm = LocalLLM("ollama", model, "http://127.0.0.1:11434",
                   timeout=900, retries=1)
    devanagari = (VERSES[index % len(VERSES)] + " "
                  + VERSES[(index + 3) % len(VERSES)])
    verse = Verse(
        id=f"bench{index:06d}", global_index=index + 1, chapter_index=1,
        number=str(index + 1), devanagari=devanagari,
        telugu=devanagari_to_telugu(devanagari),
    )
    context = (
        "Chapter: benchmark\n"
        f"Previous verse: {VERSES[(index + 1) % len(VERSES)]}\n"
        f"Next verse: {VERSES[(index + 2) % len(VERSES)]}"
    )
    ok = True
    try:
        generate_verse(llm, verse, context=context)
    except Exception:
        ok = False
    prompt_tokens, output_tokens = _stats(llm)
    return prompt_tokens, output_tokens, ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default="qwen3:30b-a3b-instruct-2507-q4_K_M")
    parser.add_argument("--workers", default="8,16,24,32,48,64")
    parser.add_argument("--requests-per-worker", type=int, default=None,
                        help="default 2, or 1 with --realistic")
    parser.add_argument("--realistic", action="store_true",
                        help="benchmark complete verse tasks with real "
                             "prompts instead of short synthetic prompts")
    args = parser.parse_args()
    requests_per_worker = args.requests_per_worker
    if requests_per_worker is None:
        requests_per_worker = 1 if args.realistic else 2

    worker_counts = [int(value) for value in args.workers.split(",")
                     if value.strip()]
    print(f"Model: {args.model}")
    print("Mode: " + ("realistic verse tasks" if args.realistic
                      else "short synthetic prompts"))
    print("Reminder: OLLAMA_NUM_PARALLEL must be at least "
          f"{max(worker_counts)} and Ollama must have been restarted.")
    task = one_verse_task if args.realistic else one_request
    for workers in worker_counts:
        requests = workers * requests_per_worker
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(
                lambda index: task(args.model, index),
                range(requests)))
        elapsed = time.monotonic() - started
        prompt_total = sum(r[0] for r in results)
        output_total = sum(r[1] for r in results)
        failures = sum(1 for r in results if not r[2])
        unit = "verses" if args.realistic else "requests"
        print(f"workers={workers:2d} {unit}={requests:2d} "
              f"prompt_tokens={prompt_total:6d} "
              f"output_tokens={output_total:6d} elapsed={elapsed:6.1f}s "
              f"aggregate={output_total / elapsed:6.1f} tokens/sec "
              f"{unit}/min={requests / elapsed * 60:5.1f} "
              f"failures={failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Continuous Batching Throughput Benchmark (1x, 2x, 4x concurrent requests).
Usage: python3 benchmarks/bench_parallel.py --url http://127.0.0.1:8081 --model Qwen3.5-9B
"""
import argparse
import concurrent.futures
import json
import time
import urllib.request

PROMPTS = [
    "Write a concise explanation of how TCP congestion control works, including slow start and AIMD.",
    "Explain the difference between processes, threads, and async coroutines in Linux with brief examples.",
    "Describe how B-trees work in database indexes and why they are preferred over binary search trees on disk.",
    "Explain how virtual memory, page tables, and the TLB work together on modern x86-64 CPUs.",
]


def run_one(url, model, prompt, max_tokens):
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        d = json.load(resp)
    dt = time.perf_counter() - t0
    t = d.get("timings", {})
    return {
        "wall": dt,
        "pred_n": t.get("predicted_n", 0),
        "pred_tps": t.get("predicted_per_second", 0.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="Qwen3.5-9B")
    ap.add_argument("--max-tokens", type=int, default=200)
    args = ap.parse_args()

    for n in (1, 2, 4):
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            results = list(ex.map(lambda p: run_one(args.url, args.model, p, args.max_tokens), PROMPTS[:n]))
        wall = time.perf_counter() - t0
        total_toks = sum(r["pred_n"] for r in results)
        avg_per_stream = sum(r["pred_tps"] for r in results) / n
        combined_wall = total_toks / wall
        peak_decode = avg_per_stream * n
        print(
            f"Parallel={n}: total_tokens={total_toks} in {wall:.2f}s | "
            f"wall_combined={combined_wall:.1f} tok/s | peak_decode={peak_decode:.1f} tok/s | "
            f"avg_per_stream={avg_per_stream:.1f} tok/s"
        )


if __name__ == "__main__":
    main()

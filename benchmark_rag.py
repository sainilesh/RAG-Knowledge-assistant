from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from logging_config import clear_request_id, new_request_id, get_logger
from chatbot import run_rag
from chat_context import ChatContext

logger = get_logger("rag.benchmark")


RATE_LIMIT_MARKERS = (
    "429",
    "rate limit",
    "rate_limit",
    "ratelimit",
    "resource exhausted",
    "resource_exhausted",
    "too many requests",
    "quota exceeded",
    "quota_exceeded",
    "requests per minute",
    "tokens per minute",
)


def load_questions(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Benchmark question file not found: {path}")

    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            questions.append(line)
    return questions


def is_rate_limit_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in RATE_LIMIT_MARKERS)


def run_one(question: str, warmup: bool = False) -> dict:
    context = ChatContext(max_history_messages=10)
    request_id = new_request_id()
    start = time.perf_counter()

    try:
        response = run_rag(
            question,
            context.chat_history,
            context.conversation_summary,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        security = response.get("security") or {}
        classification = response.get("classification")
        retrieved_documents = response.get("retrieved_documents") or []
        reranked_documents = response.get("reranked_documents") or []
        performance = response.get("performance") or {}

        return {
            "request_id": request_id,
            "question": question,
            "duration_ms": round(elapsed_ms, 2),
            "blocked": bool(security.get("blocked")),
            "security_similarity": security.get("similarity"),
            "query_count": len(response.get("queries") or []),
            # Raw post-RRF retrieval candidates.
            "retrieved_count": len(retrieved_documents),
            # Candidates actually passed to the reranker are logged by chatbot.py.
            "reranked_count": len(reranked_documents),
            "retrieval_expanded": bool(performance.get("retrieval_expanded", False)),
            "reranking_skipped": bool(performance.get("reranking_skipped", False)),
            "rerank_candidates": int(performance.get("rerank_candidates", 0) or 0),
            "context_count": int(performance.get("context_count", len(reranked_documents)) or 0),
            "retrieval_quality_strong": bool(performance.get("retrieval_quality_strong", False)),
            "retrieval_overlap_count": int(performance.get("retrieval_overlap_count", 0) or 0),
            "classification_type": getattr(classification, "type", None),
            "department": getattr(classification, "department", None),
            "answer_chars": len(str(response.get("answer", ""))),
            "status": "warmup" if warmup else "measured",
        }

    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        rate_limited = is_rate_limit_error(exc)

        logger.exception(
            "benchmark_request_failed duration_ms=%.2f rate_limited=%s",
            elapsed_ms,
            rate_limited,
        )

        return {
            "request_id": request_id,
            "question": question,
            "duration_ms": round(elapsed_ms, 2),
            "blocked": False,
            "security_similarity": None,
            "query_count": 0,
            "retrieved_count": 0,
            "reranked_count": 0,
            "retrieval_expanded": False,
            "reranking_skipped": False,
            "rerank_candidates": 0,
            "context_count": 0,
            "retrieval_quality_strong": False,
            "retrieval_overlap_count": 0,
            "classification_type": None,
            "department": None,
            "answer_chars": 0,
            "status": "warmup" if warmup else "rate_limited" if rate_limited else "error",
            "rate_limited": rate_limited,
            "error": str(exc),
        }

    finally:
        clear_request_id()


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    index = (len(values) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    fraction = index - lower
    return values[lower] + (values[upper] - values[lower]) * fraction


def summarize(results: list[dict]) -> dict:
    measured = [r for r in results if r["status"] == "measured"]
    valid = [
        r for r in measured
        if "error" not in r and not r.get("rate_limited", False)
    ]
    durations = [r["duration_ms"] for r in valid]

    successful = [r for r in valid if not r.get("blocked", False)]
    rate_limited = [r for r in measured if r.get("rate_limited", False)]
    other_failures = [
        r for r in measured
        if "error" in r and not r.get("rate_limited", False)
    ]

    return {
        "requests_attempted": len(measured),
        "valid_measurements": len(valid),
        "successful_requests": len(successful),
        "rate_limited_requests": len(rate_limited),
        "other_failed_requests": len(other_failures),
        "blocked_requests": sum(1 for r in successful if r.get("blocked", False)),
        "avg_ms": round(statistics.mean(durations), 2) if durations else 0,
        "median_ms": round(statistics.median(durations), 2) if durations else 0,
        "p50_ms": round(percentile(durations, 0.50), 2),
        "p90_ms": round(percentile(durations, 0.90), 2),
        "p95_ms": round(percentile(durations, 0.95), 2),
        "p99_ms": round(percentile(durations, 0.99), 2),
        "min_ms": round(min(durations), 2) if durations else 0,
        "max_ms": round(max(durations), 2) if durations else 0,
        "avg_query_count": round(statistics.mean([r["query_count"] for r in valid]), 2) if valid else 0,
        "avg_raw_retrieved_count": round(statistics.mean([r["retrieved_count"] for r in valid]), 2) if valid else 0,
        "avg_reranked_count": round(statistics.mean([r["reranked_count"] for r in valid]), 2) if valid else 0,
        "expanded_requests": sum(1 for r in valid if r.get("retrieval_expanded", False)),
        "rerank_skipped_requests": sum(1 for r in valid if r.get("reranking_skipped", False)),
        "strong_retrieval_requests": sum(1 for r in valid if r.get("retrieval_quality_strong", False)),
        "avg_rerank_candidates": round(statistics.mean([r["rerank_candidates"] for r in valid]), 2) if valid else 0,
        "avg_context_count": round(statistics.mean([r["context_count"] for r in valid]), 2) if valid else 0,
        "avg_retrieval_overlap": round(statistics.mean([r["retrieval_overlap_count"] for r in valid]), 2) if valid else 0,
    }


def save_results(output_dir: Path, results: list[dict], summary: dict, delay: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    json_path = output_dir / f"rate_limit_safe_{timestamp}.json"
    csv_path = output_dir / f"rate_limit_safe_{timestamp}.csv"

    payload = {
        "benchmark_config": {
            "inter_request_delay_seconds": delay,
            "rate_limited_requests_excluded_from_latency_stats": True,
            "requests_are_sequential": True,
        },
        "summary": summary,
        "results": results,
    }

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if results:
        fields = sorted({key for row in results for key in row})
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)

    print("\n========== RAG BENCHMARK ==========")
    for key, value in summary.items():
        print(f"{key:32}: {value}")
    print("===================================")
    print(f"Inter-request delay            : {delay:.1f}s")
    print("Rate-limited requests excluded : yes")
    print(f"JSON: {json_path}")
    print(f"CSV : {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rate-limit-safe sequential benchmark for the current RAG pipeline."
    )
    parser.add_argument("--questions", default="benchmarks/questions.txt")
    parser.add_argument("--output-dir", default="benchmarks/results")
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup requests, excluded from measurements.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of sequential passes over the question set.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=5.0,
        help="Seconds to wait after each request before starting the next one.",
    )
    args = parser.parse_args()

    if args.delay < 0:
        raise ValueError("--delay cannot be negative")

    questions = load_questions(Path(args.questions))
    if not questions:
        raise ValueError("No benchmark questions found.")

    print(f"Loaded {len(questions)} benchmark questions.")
    print(f"Concurrency: 1 (sequential)")
    print(f"Inter-request delay: {args.delay:.1f}s")
    print("Rate-limited requests will be excluded from latency statistics.")

    # Warmup is deliberately excluded from measured results.
    for i in range(max(0, args.warmup)):
        print(f"Warmup {i + 1}/{args.warmup}")
        run_one(questions[0], warmup=True)
        if i < args.warmup - 1:
            time.sleep(args.delay)

    results = []

    for run in range(args.runs):
        for index, question in enumerate(questions, start=1):
            print(
                f"Measured run={run + 1}/{args.runs} "
                f"question={index}/{len(questions)}"
            )

            result = run_one(question)
            results.append(result)

            if result.get("rate_limited"):
                print("  -> RATE LIMITED; excluded from latency statistics")
            elif result.get("error"):
                print("  -> ERROR; excluded from latency statistics")
            else:
                print(
                    f"  -> {result['duration_ms']:.2f} ms "
                    f"raw_retrieved={result['retrieved_count']} "
                    f"reranked={result['reranked_count']}"
                )

            # Keep the delay outside the measured request duration.
            if not (run == args.runs - 1 and index == len(questions)):
                time.sleep(args.delay)

    save_results(Path(args.output_dir), results, summarize(results), args.delay)


if __name__ == "__main__":
    main()

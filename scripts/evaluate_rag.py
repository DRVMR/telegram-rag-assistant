#!/usr/bin/env python3
"""Evaluate RAG pipeline quality using test question-answer pairs."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from bot.config import settings
from bot.services.llm import LLMService
from bot.services.rag import RAGPipeline
from bot.services.vector_store import VectorStoreService


EVAL_QUESTIONS = [
    "What is the main topic of the uploaded documents?",
    "Summarize the key points from the documents.",
    "What technical details are mentioned?",
]


async def evaluate(questions: List[str], user_id: int = 0) -> None:
    """Run evaluation queries and report metrics."""
    vector_store = VectorStoreService()
    await vector_store.init_collection()
    rag = RAGPipeline(vector_store=vector_store)

    results = []
    print(f"\n{'='*60}")
    print("RAG Pipeline Evaluation")
    print(f"{'='*60}\n")

    for q in questions:
        print(f"Q: {q}")
        try:
            response, chunks, elapsed_ms = await rag.query(
                question=q,
                user_id=user_id,
            )
            print(f"A: {response[:200]}...")
            print(f"   Chunks retrieved: {chunks} | Time: {elapsed_ms}ms\n")
            results.append({
                "question": q,
                "answer": response,
                "chunks": chunks,
                "elapsed_ms": elapsed_ms,
                "status": "ok",
            })
        except Exception as e:
            print(f"ERROR: {e}\n")
            results.append({"question": q, "error": str(e), "status": "failed"})

    # Summary stats
    ok = [r for r in results if r["status"] == "ok"]
    avg_chunks = sum(r["chunks"] for r in ok) / len(ok) if ok else 0
    avg_time = sum(r["elapsed_ms"] for r in ok) / len(ok) if ok else 0

    print(f"{'='*60}")
    print(f"Summary: {len(ok)}/{len(questions)} successful")
    print(f"Avg chunks retrieved: {avg_chunks:.1f}")
    print(f"Avg response time: {avg_time:.0f}ms")

    # Save results
    output_path = Path("eval_results.json")
    output_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline")
    parser.add_argument("--questions", type=Path, help="JSON file with test questions")
    parser.add_argument("--user-id", type=int, default=0)
    args = parser.parse_args()

    questions = EVAL_QUESTIONS
    if args.questions and args.questions.exists():
        questions = json.loads(args.questions.read_text())

    asyncio.run(evaluate(questions, args.user_id))

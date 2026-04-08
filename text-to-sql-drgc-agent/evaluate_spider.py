"""
Spider Benchmark Evaluation Script
Runs the text-to-SQL agent on Spider dev/train questions and computes execution accuracy.

Usage:
    python evaluate_spider.py                          # evaluate dev set (all)
    python evaluate_spider.py --split dev --limit 50   # first 50 dev questions
    python evaluate_spider.py --split train --limit 20
    python evaluate_spider.py --db concert_singer      # only one database
"""

import json
import argparse
import sqlite3
import time
from pathlib import Path
from loguru import logger
from graph import run_agent

SPIDER_DIR = Path("./data/spider/spider_data")
DB_DIR = SPIDER_DIR / "database"


def load_questions(split: str = "dev") -> list:
    """Load Spider questions from JSON file."""
    if split == "dev":
        path = SPIDER_DIR / "dev.json"
    elif split == "train":
        path = SPIDER_DIR / "train_spider.json"
    else:
        raise ValueError(f"Unknown split: {split}. Use 'dev' or 'train'.")

    with open(path) as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} questions from {split} split")
    return data


def execute_gold_sql(db_id: str, sql: str):
    """Execute gold SQL on the Spider database and return results."""
    db_path = DB_DIR / db_id / f"{db_id}.sqlite"
    if not db_path.exists():
        return None, f"Database not found: {db_path}"
    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        conn.close()
        return set(rows), None
    except Exception as e:
        return None, str(e)


def results_match(predicted_rows, gold_rows) -> bool:
    """Check if predicted results match gold results (order-independent)."""
    if predicted_rows is None or gold_rows is None:
        return False
    try:
        return set(map(tuple, predicted_rows)) == set(map(tuple, gold_rows))
    except Exception:
        return predicted_rows == gold_rows


def evaluate(split: str = "dev", limit: int = None, db_filter: str = None, output_file: str = None):
    """Run evaluation and print results."""

    questions = load_questions(split)

    # Filter by db_id if specified
    if db_filter:
        questions = [q for q in questions if q["db_id"] == db_filter]
        logger.info(f"Filtered to {len(questions)} questions for db '{db_filter}'")

    # Apply limit
    if limit:
        questions = questions[:limit]

    logger.info(f"Evaluating {len(questions)} questions...")

    results = []
    correct = 0
    errors = 0

    for i, item in enumerate(questions):
        db_id = item["db_id"]
        question = item["question"]
        gold_sql = item["query"]

        logger.info(f"\n[{i+1}/{len(questions)}] db={db_id} | {question}")

        start = time.time()
        try:
            # Run the agent
            result = run_agent(question, db_id=db_id)
            elapsed = time.time() - start

            pred_sql = result.get("sql_query", "")
            agent_error = result.get("error")

            # Execute gold SQL
            gold_rows, gold_err = execute_gold_sql(db_id, gold_sql)

            # Execute predicted SQL
            if pred_sql and not agent_error:
                pred_rows, pred_err = execute_gold_sql(db_id, pred_sql)
            else:
                pred_rows, pred_err = None, agent_error

            # Compare
            match = results_match(pred_rows, gold_rows)
            if match:
                correct += 1

            entry = {
                "id": i,
                "db_id": db_id,
                "question": question,
                "gold_sql": gold_sql,
                "predicted_sql": pred_sql,
                "match": match,
                "agent_error": agent_error,
                "pred_exec_error": pred_err,
                "elapsed_s": round(elapsed, 2),
                "iterations": result.get("iterations", 0),
                "cache_hit": result.get("cache_hit", False),
            }
            results.append(entry)

            status = "✓" if match else "✗"
            logger.info(f"  {status} Match={match} | {elapsed:.1f}s | SQL: {pred_sql[:80] if pred_sql else 'None'}")

        except Exception as e:
            errors += 1
            elapsed = time.time() - start
            logger.error(f"  Exception: {e}")
            results.append({
                "id": i, "db_id": db_id, "question": question,
                "gold_sql": gold_sql, "predicted_sql": None,
                "match": False, "agent_error": str(e),
                "elapsed_s": round(elapsed, 2), "iterations": 0, "cache_hit": False
            })

    # Summary
    total = len(results)
    accuracy = correct / total * 100 if total > 0 else 0

    print("\n" + "="*60)
    print("SPIDER BENCHMARK RESULTS")
    print("="*60)
    print(f"Split:            {split}")
    print(f"Total questions:  {total}")
    print(f"Correct:          {correct}")
    print(f"Accuracy:         {accuracy:.2f}%")
    print(f"Errors:           {errors}")
    avg_time = sum(r["elapsed_s"] for r in results) / total if total else 0
    print(f"Avg time/query:   {avg_time:.1f}s")
    print("="*60)

    # Per-database breakdown
    db_stats = {}
    for r in results:
        d = r["db_id"]
        if d not in db_stats:
            db_stats[d] = {"total": 0, "correct": 0}
        db_stats[d]["total"] += 1
        if r["match"]:
            db_stats[d]["correct"] += 1

    print("\nPer-database accuracy (top/bottom 5):")
    sorted_dbs = sorted(db_stats.items(), key=lambda x: x[1]["correct"]/x[1]["total"], reverse=True)
    for db, s in sorted_dbs[:5]:
        acc = s["correct"] / s["total"] * 100
        print(f"  {db:<30} {s['correct']}/{s['total']} ({acc:.0f}%)")
    if len(sorted_dbs) > 5:
        print("  ...")
        for db, s in sorted_dbs[-3:]:
            acc = s["correct"] / s["total"] * 100
            print(f"  {db:<30} {s['correct']}/{s['total']} ({acc:.0f}%)")

    # Save results
    if output_file is None:
        output_file = f"spider_eval_{split}_{total}q.json"
    with open(output_file, "w") as f:
        json.dump({
            "summary": {
                "split": split, "total": total, "correct": correct,
                "accuracy": accuracy, "errors": errors
            },
            "results": results
        }, f, indent=2)
    print(f"\nDetailed results saved to: {output_file}")

    return accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Text-to-SQL agent on Spider benchmark")
    parser.add_argument("--split", default="dev", choices=["dev", "train"], help="Dataset split")
    parser.add_argument("--limit", type=int, default=None, help="Max number of questions to evaluate")
    parser.add_argument("--db", default=None, help="Filter to a specific database (e.g. concert_singer)")
    parser.add_argument("--output", default=None, help="Output JSON file path")
    args = parser.parse_args()

    evaluate(split=args.split, limit=args.limit, db_filter=args.db, output_file=args.output)

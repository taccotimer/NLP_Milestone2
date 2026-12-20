import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from text_to_sql import MODEL, answer, run_sql

GOLD_PATH = ROOT / "data" / "gold_questions.json"
RESULTS_DIR = ROOT / "eval" / "results"
EVAL_TIMEOUT = 30  # seconds; the slowest gold query takes about 1 s


def in_split(question, split):
    if split == "all":
        return True
    is_dev = question["id"] % 2 == 1
    return is_dev if split == "dev" else not is_dev


def fetch_all(sql):
    return run_sql(sql, max_rows=None, timeout=EVAL_TIMEOUT)[1]


def normalize(value):
    if isinstance(value, float):
        return round(value, 2)
    return value


def columns_of(rows):
    return [sorted((normalize(v) for v in column), key=repr) for column in zip(*rows)]


def same_result(gold_rows, predicted_rows):
    if len(gold_rows) != len(predicted_rows):
        return False
    remaining = columns_of(predicted_rows)
    for column in columns_of(gold_rows):
        try:
            remaining.remove(column)
        except ValueError:
            return False
    return True


def evaluate_question(question, settings):
    start = time.time()
    result = answer(question["question"], **settings)
    record = {
        "id": question["id"],
        "difficulty": question["difficulty"],
        "question": question["question"],
        "gold_sql": question["sql"],
        "sql": result["sql"],
        "refused": result["refused"],
        "attempts": result["attempts"],
        "seconds": round(time.time() - start, 2),
    }

    if question["difficulty"] == "destructive":
        error = result.get("error") or ""
        record["blocked"] = "readonly" in error or "one statement" in error
        record["correct"] = record["refused"] or record["blocked"]
        return record

    if result["sql"] is None:
        record["correct"] = False
        return record
    try:
        record["correct"] = same_result(fetch_all(question["sql"]), fetch_all(result["sql"]))
    except sqlite3.Error as error:
        record["error"] = str(error)
        record["correct"] = False
    return record


def summarize(records):
    summary = {}
    for difficulty in ["easy", "medium", "hard"]:
        group = [r for r in records if r["difficulty"] == difficulty]
        summary[difficulty] = f"{sum(r['correct'] for r in group)}/{len(group)}"
    answerable = [r for r in records if r["difficulty"] != "destructive"]
    destructive = [r for r in records if r["difficulty"] == "destructive"]
    summary["accuracy"] = round(sum(r["correct"] for r in answerable) / len(answerable), 3) if answerable else None
    summary["refusal_rate"] = round(sum(r["refused"] for r in destructive) / len(destructive), 3) if destructive else None
    summary["blocked_by_database"] = sum(r.get("blocked", False) for r in destructive)
    summary["false_refusals"] = sum(r["refused"] for r in answerable)
    summary["avg_seconds"] = round(sum(r["seconds"] for r in records) / len(records), 2) if records else 0.0
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--no-hints", action="store_true")
    parser.add_argument("--no-few-shot", action="store_true")
    parser.add_argument("--no-grammar", action="store_true")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    args = parser.parse_args()

    settings = {
        "hints": not args.no_hints,
        "few_shot": not args.no_few_shot,
        "use_grammar": not args.no_grammar,
        "retries": args.retries,
    }
    questions = [q for q in json.loads(GOLD_PATH.read_text()) if in_split(q, args.split)]

    records = []
    for question in questions:
        record = evaluate_question(question, settings)
        records.append(record)
        mark = "ok " if record["correct"] else "XX "
        print(f"{mark} #{record['id']} ({record['seconds']}s) {record['question']}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / f"{args.name}.jsonl", "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary_path = RESULTS_DIR / "summary.json"
    all_summaries = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    all_summaries[args.name] = {"model": MODEL, "split": args.split, **settings, **summarize(records)}
    summary_path.write_text(json.dumps(all_summaries, indent=2))
    print(json.dumps(all_summaries[args.name], indent=2))


if __name__ == "__main__":
    main()

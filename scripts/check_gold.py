import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "books.db"
GOLD_PATH = ROOT / "data" / "gold_questions.json"
MAX_ROWS = 10


def main():
    only_id = int(sys.argv[1]) if len(sys.argv) > 1 else None
    db = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    questions = json.loads(GOLD_PATH.read_text())
    problems = []

    for q in questions:
        if only_id is not None and q["id"] != only_id:
            continue
        status = "verified" if q["verified"] else "NOT verified"
        print(f"\n#{q['id']} [{q['difficulty']}, {status}] {q['question']}")
        if q["sql"] is None:
            print("  expected: refuse")
            continue
        print(f"  SQL: {q['sql']}")
        try:
            rows = db.execute(q["sql"]).fetchall()
        except sqlite3.Error as error:
            print(f"  ERROR: {error}")
            problems.append((q["id"], str(error)))
            continue
        for row in rows[:MAX_ROWS]:
            print(f"  -> {row}")
        if len(rows) > MAX_ROWS:
            print(f"  ... {len(rows)} rows")
        if not rows or rows == [(None,)] or rows == [(0,)]:
            problems.append((q["id"], "empty result"))

    verified = sum(q["verified"] for q in questions)
    print(f"\n{verified}/{len(questions)} verified")
    for question_id, problem in problems:
        print(f"problem in #{question_id}: {problem}")


if __name__ == "__main__":
    main()

import sqlite3

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from text_to_sql import (REFUSAL_MESSAGE, ROOT, answer, answer_in_words, is_read_query, result_facts,
                         run_sql)

app = FastAPI(title="Book database Text-to-SQL")


class Question(BaseModel):
    question: str


class Sql(BaseModel):
    sql: str


class QuestionAndSql(BaseModel):
    question: str
    sql: str


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query(body: Question):
    result = answer(body.question)
    if "rows" in result and "error" not in result:
        result["facts"] = result_facts(result["columns"], result["rows"])
        if not result["facts"]:
            result["answer"], result["answer_checked"] = answer_in_words(
                body.question, result["columns"], result["rows"])
    return {"question": body.question, **result}


@app.post("/generate")
def generate(body: Question):
    result = answer(body.question)
    return {
        "question": body.question,
        "sql": result["sql"],
        "refused": result["refused"],
        "error": result.get("error") if result["refused"] else None,
        "attempts": result["attempts"],
    }


@app.post("/run")
def run(body: Sql):
    if not is_read_query(body.sql):
        return {"sql": body.sql, "error": REFUSAL_MESSAGE}
    try:
        columns, rows = run_sql(body.sql)
    except sqlite3.Error as error:
        return {"sql": body.sql, "error": str(error)}
    return {"sql": body.sql, "columns": columns, "rows": rows, "facts": result_facts(columns, rows)}


@app.post("/answer")
def answer_sentence(body: QuestionAndSql):
    """Run the query again and put its result into a sentence."""
    if not is_read_query(body.sql):
        return {"error": REFUSAL_MESSAGE}
    try:
        columns, rows = run_sql(body.sql)
    except sqlite3.Error as error:
        return {"error": str(error)}
    text, checked = answer_in_words(body.question, columns, rows)
    return {"answer": text, "checked": checked}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

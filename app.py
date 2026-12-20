import math
import sqlite3

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from text_to_sql import (MAX_ROWS, REFUSAL_MESSAGE, ROOT, answer, answer_in_words,
                         is_read_query, result_facts, run_sql)

app = FastAPI(title="Book database Text-to-SQL")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty.")
        return value


class Sql(BaseModel):
    sql: str = Field(min_length=1, max_length=10000)

    @field_validator("sql")
    @classmethod
    def sql_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("SQL must not be empty.")
        return value


class QuestionAndSql(Question, Sql):
    pass  # the validators of both parents apply, so their names must differ


def json_safe(value):
    """Values JSON cannot carry: blobs become text (or hex), infinity becomes a string."""
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return f"x'{value.hex()}'"
    if isinstance(value, float) and math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


def json_safe_rows(rows):
    return [[json_safe(value) for value in row] for row in rows]


def _call_llm_or_http_error(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query(body: Question):
    result = _call_llm_or_http_error(answer, body.question, execute=True)
    if "rows" in result and "error" not in result:
        result["facts"] = result_facts(result["columns"], result["rows"])
        if not result["facts"]:
            result["answer"], result["answer_checked"] = _call_llm_or_http_error(
                answer_in_words, body.question, result["columns"], result["rows"]
            )
        result["rows"] = json_safe_rows(result["rows"])
    return {"question": body.question, **result}


@app.post("/generate")
def generate(body: Question):
    result = _call_llm_or_http_error(answer, body.question, execute=False)
    return {
        "question": body.question,
        "sql": result["sql"],
        "refused": result["refused"],
        "error": result.get("error"),
        "attempts": result["attempts"],
    }


@app.post("/run")
def run(body: Sql):
    if not is_read_query(body.sql):
        return {"sql": body.sql, "error": REFUSAL_MESSAGE}
    try:
        columns, rows = run_sql(body.sql, max_rows=MAX_ROWS + 1)
    except sqlite3.Error as error:
        return {"sql": body.sql, "error": str(error)}
    truncated = len(rows) > MAX_ROWS
    rows = rows[:MAX_ROWS]
    return {
        "sql": body.sql,
        "columns": columns,
        "rows": json_safe_rows(rows),
        "truncated": truncated,
        "facts": result_facts(columns, rows, truncated),
    }


@app.post("/answer")
def answer_sentence(body: QuestionAndSql):
    """Run the query again and put its result into a sentence."""
    if not is_read_query(body.sql):
        return {"error": REFUSAL_MESSAGE}
    try:
        columns, rows = run_sql(body.sql)
    except sqlite3.Error as error:
        return {"error": str(error)}
    text, checked = _call_llm_or_http_error(answer_in_words, body.question, columns, rows)
    return {"answer": text, "checked": checked}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

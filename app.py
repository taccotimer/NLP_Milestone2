import sqlite3

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from text_to_sql import MAX_ROWS, REFUSAL_MESSAGE, ROOT, answer, is_read_query, run_sql

app = FastAPI(title="Book database Text-to-SQL")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty.")
        return value


class Sql(BaseModel):
    sql: str = Field(min_length=1, max_length=10000)

    @field_validator("sql")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("SQL must not be empty.")
        return value


def _answer_or_http_error(question: str, execute: bool = True) -> dict:
    try:
        return answer(question, execute=execute)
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
    return {"question": body.question, **_answer_or_http_error(body.question, execute=True)}


@app.post("/generate")
def generate(body: Question):
    result = _answer_or_http_error(body.question, execute=False)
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
    return {"sql": body.sql, "columns": columns, "rows": rows[:MAX_ROWS], "truncated": truncated}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

import sqlite3

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from text_to_sql import REFUSAL_MESSAGE, ROOT, answer, is_read_query, run_sql

app = FastAPI(title="Book database Text-to-SQL")


class Question(BaseModel):
    question: str


class Sql(BaseModel):
    sql: str


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query(body: Question):
    return {"question": body.question, **answer(body.question)}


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
    return {"sql": body.sql, "columns": columns, "rows": rows}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

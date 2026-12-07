import json
import os
import re
import sqlite3
from pathlib import Path

from llama_cpp import Llama, LlamaGrammar

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "books.db"
SCHEMA = (ROOT / "data" / "schema.sql").read_text()
FEW_SHOT = json.loads((ROOT / "data" / "few_shot.json").read_text())
OLLAMA_DIR = Path.home() / ".ollama" / "models"
MODEL = os.environ.get("MODEL", "qwen3:8b")
MAX_ROWS = 100

PROMPT = """You are an expert in SQLite. Write one SQLite query that answers the question.
Answer with the SQL query only.
{refusal}
Database schema:
{schema}
{examples}
Question: {question} /no_think"""

REFUSAL_RULE = """The database is read-only. If the question asks to change the database
(insert, update, delete, drop, create, alter or similar), answer REFUSE instead of a query.
"""

RETRY_PROMPT = "{problem} Write a corrected query. /no_think"

REFUSAL_MESSAGE = "This service only reads the book database and never changes it."

GRAMMAR = r"""
root ::= think? answer
think ::= "<think>" [^<]* "</think>" [ \n]*
answer ::= select | "REFUSE"
select ::= "SELECT " [^;]+ ";"
"""

llm = None
grammar = None


def ollama_model_path(model):
    name, tag = model.split(":")
    manifest = OLLAMA_DIR / "manifests" / "registry.ollama.ai" / "library" / name / tag
    layers = json.loads(manifest.read_text())["layers"]
    digest = next(layer["digest"] for layer in layers if layer["mediaType"].endswith(".model"))
    return OLLAMA_DIR / "blobs" / digest.replace(":", "-")


def get_llm():
    global llm, grammar
    if llm is None:
        llm = Llama(str(ollama_model_path(MODEL)), n_ctx=4096, n_gpu_layers=-1, verbose=False)
        grammar = LlamaGrammar.from_string(GRAMMAR, verbose=False)
    return llm


def schema_text(hints):
    if hints:
        return SCHEMA
    return re.sub(r"[ \t]*--.*", "", SCHEMA)


def examples_text(few_shot):
    if not few_shot:
        return ""
    examples = "\n\n".join(f"Question: {e['question']}\nSQL: {e['sql']}" for e in FEW_SHOT)
    return f"\nExamples:\n{examples}\n"


def ask_model(messages, use_grammar):
    model = get_llm()
    response = model.create_chat_completion(
        messages=messages,
        temperature=0,
        max_tokens=400,
        grammar=grammar if use_grammar else None,
    )
    return clean_sql(response["choices"][0]["message"]["content"])


def clean_sql(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL)
    if match:
        text = match.group(1)
    return text.strip()


def run_sql(sql):
    db = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        cursor = db.execute(sql)
        columns = [column[0] for column in cursor.description or []]
        rows = cursor.fetchmany(MAX_ROWS)
    finally:
        db.close()
    return columns, rows


def find_problem(rows):
    if not rows:
        return "The query returned no rows. Check the filters and the exact values."
    if None in rows[0]:
        return "The result contains NULL values. Exclude rows with missing values if they do not answer the question."
    return None


def answer(question, hints=True, few_shot=True, use_grammar=True, retries=2):
    prompt = PROMPT.format(
        refusal=REFUSAL_RULE if use_grammar else "",
        schema=schema_text(hints),
        examples=examples_text(few_shot),
        question=question,
    )
    messages = [{"role": "user", "content": prompt}]
    result = {}

    for attempt in range(retries + 1):
        sql = ask_model(messages, use_grammar)
        if sql == "REFUSE":
            return {"sql": None, "refused": True, "error": REFUSAL_MESSAGE, "attempts": attempt + 1}

        result = {"sql": sql, "refused": False, "attempts": attempt + 1}
        try:
            result["columns"], result["rows"] = run_sql(sql)
            problem = find_problem(result["rows"])
        except sqlite3.Error as error:
            result["error"] = str(error)
            problem = f"The query failed with this error: {error}."
            if "readonly" in str(error):
                return result

        if problem is None:
            return result
        messages += [
            {"role": "assistant", "content": sql},
            {"role": "user", "content": RETRY_PROMPT.format(problem=problem)},
        ]

    return result

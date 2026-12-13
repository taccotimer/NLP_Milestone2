import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

from llama_cpp import Llama, LlamaGrammar

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "books.db"
SCHEMA = (ROOT / "data" / "schema.sql").read_text()
FEW_SHOT = json.loads((ROOT / "data" / "few_shot.json").read_text())
OLLAMA_DIR = Path.home() / ".ollama" / "models"
MODEL = os.environ.get("MODEL", "qwen3:8b")
MAX_ROWS = 100
MAX_TOKENS = 400
QUERY_TIMEOUT = 5  # seconds a query may run before it is stopped

# "/no_think" switches off the thinking mode of Qwen3; other models would copy it into the SQL.
NO_THINK = " /no_think" if MODEL.startswith("qwen3") else ""

PROMPT = """You are an expert in SQLite. Write one SQLite query that answers the question.
Answer with the SQL query only.
{refusal}
Database schema:
{schema}
{examples}
Question: {question}""" + NO_THINK

REFUSAL_RULE = """The database is read-only. If the question asks to change the database
(insert, update, delete, drop, create, alter or similar), answer REFUSE instead of a query.
"""

RETRY_PROMPT = "{problem} Write a corrected query." + NO_THINK

REFUSAL_MESSAGE = "This service only reads the book database and never changes it."
TIMEOUT_MESSAGE = f"The query took longer than {QUERY_TIMEOUT} seconds and was stopped."
CUT_OFF_MESSAGE = "The model's answer was cut off before the query was complete."

# One SELECT (or WITH ... SELECT) query or the word REFUSE. Semicolons are only allowed
# inside string literals, so the model cannot add a second statement. The closing ";" is
# optional: if it were required, a model that wants to stop early would be forced to keep
# writing until it happened to produce one.
GRAMMAR = r"""
root ::= think? answer
think ::= "<think>" [^<]* "</think>" [ \n]*
answer ::= query | "REFUSE"
query ::= ("SELECT" | "WITH") [ \n] body ";"?
body ::= (char | string)+
char ::= [^;'`]
string ::= "'" [^']* "'"
"""

llm = None
grammar = None
llm_lock = threading.Lock()  # a Llama instance must not be used by two requests at once


def ollama_model_path(model):
    name, _, tag = model.partition(":")
    if "/" not in name:
        name = f"library/{name}"
    manifest = OLLAMA_DIR / "manifests" / "registry.ollama.ai" / name / (tag or "latest")
    if not manifest.exists():
        raise FileNotFoundError(f"Model {model} not found in {OLLAMA_DIR}. Run: ollama pull {model}")
    layers = json.loads(manifest.read_text())["layers"]
    digest = next(layer["digest"] for layer in layers if layer["mediaType"].endswith(".model"))
    return OLLAMA_DIR / "blobs" / digest.replace(":", "-")


def get_llm():
    global llm, grammar
    with llm_lock:
        if llm is None:
            grammar = LlamaGrammar.from_string(GRAMMAR, verbose=False)
            llm = Llama(str(ollama_model_path(MODEL)), n_ctx=4096, n_gpu_layers=-1, verbose=False)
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
    """Return the model's SQL and whether the answer was complete (not cut off)."""
    model = get_llm()
    with llm_lock:
        response = model.create_chat_completion(
            messages=messages,
            temperature=0,
            max_tokens=MAX_TOKENS,
            grammar=grammar if use_grammar else None,
        )
    choice = response["choices"][0]
    return clean_sql(choice["message"]["content"]), choice["finish_reason"] != "length"


def clean_sql(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL)
    if match:
        text = match.group(1)
    return text.strip()


def is_read_query(sql):
    return sql.lstrip().upper().startswith(("SELECT", "WITH"))


def run_sql(sql, max_rows=MAX_ROWS, timeout=QUERY_TIMEOUT):
    """Run one query on the read-only database. max_rows=None returns all rows."""
    db = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout
    db.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    try:
        cursor = db.execute(sql)
        columns = [column[0] for column in cursor.description or []]
        rows = cursor.fetchall() if max_rows is None else cursor.fetchmany(max_rows)
    except sqlite3.OperationalError as error:
        if str(error) == "interrupted":
            raise sqlite3.OperationalError(TIMEOUT_MESSAGE) from error
        raise
    finally:
        db.close()
    return columns, rows


def find_problem(rows):
    if not rows:
        return ("The query returned no rows. Check the filters and the exact values. "
                "If the query is correct, repeat it unchanged.")
    if None in rows[0]:
        return ("The result contains NULL values. Exclude rows with missing values if they "
                "do not answer the question. If the query is correct, repeat it unchanged.")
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
    previous_sql = None

    for attempt in range(retries + 1):
        sql, complete = ask_model(messages, use_grammar)
        if sql == "REFUSE":
            return {"sql": None, "refused": True, "error": REFUSAL_MESSAGE, "attempts": attempt + 1}

        result = {"sql": sql, "refused": False, "attempts": attempt + 1}
        if not complete:
            result["error"] = CUT_OFF_MESSAGE
            problem = "Your answer was too long and was cut off. Answer with one short SQL query only."
        else:
            try:
                result["columns"], result["rows"] = run_sql(sql)
                problem = find_problem(result["rows"])
            except sqlite3.Error as error:
                result["error"] = str(error)
                problem = f"The query failed with this error: {error}."
                if "readonly" in str(error):
                    return result

        # Stop when the result looks fine, or when the model repeats a query that ran
        # without an error: it confirms that an empty or NULL result is the answer.
        if problem is None or (sql == previous_sql and "error" not in result):
            return result
        previous_sql = sql
        messages += [
            {"role": "assistant", "content": sql},
            {"role": "user", "content": RETRY_PROMPT.format(problem=problem)},
        ]

    return result

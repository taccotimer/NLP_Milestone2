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
OLLAMA_DIR = Path(os.environ.get("OLLAMA_MODELS") or (Path.home() / ".ollama" / "models"))
MODEL = os.environ.get("MODEL", "qwen3:8b")
MAX_ROWS = 100
MAX_TOKENS = 400
QUERY_TIMEOUT = 5  # seconds a query may run before it is stopped

# "/no_think" switches off the thinking mode of Qwen3; other models would copy it into the SQL.
NO_THINK = " /no_think" if MODEL.rsplit("/", 1)[-1].startswith("qwen3") else ""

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

# Used for results without a column of amounts (a single value, a list of names, ...). Results
# with amounts get key facts worked out in Python instead (result_facts): small models describe
# trends and comparisons wrongly even when they are given the correct facts.
ANSWER_PROMPT = """Answer the question in one or two short sentences, using only the result below.
Do not mention SQL, queries, tables or columns. If the result is empty, say that nothing was found.
Do not describe trends or compare values, and do not calculate new numbers.
If there are many rows, do not list them all: name the first few and say how many there are.

Question: {question}
Result{count}:
{table}""" + NO_THINK
NUMBER_RETRY = "{problems} Write it again using only numbers from the result." + NO_THINK
ANSWER_ROWS = 20  # rows of the result shown to the model when it writes the sentence
AMOUNT_EXCLUDED = re.compile(r"(^|_)id$|year", re.IGNORECASE)  # numbers that are not amounts
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")

REFUSAL_MESSAGE = "This service only reads the book database and never changes it."
# The model answers REFUSE both for requests to change the database and for questions it
# cannot answer from the data (e.g. "What is the price of The Hobbit?"), so say both.
MODEL_REFUSAL_MESSAGE = ("The question was refused: it asks to change the database, or it cannot "
                         "be answered from the book data (titles, authors, years, languages, "
                         "ratings and tags).")
TIMEOUT_MESSAGE = f"The query took longer than {QUERY_TIMEOUT} seconds and was stopped."
CUT_OFF_MESSAGE = "The model's answer was cut off before the query was complete."

# One SELECT or WITH query or the word REFUSE. Semicolons are only allowed inside string
# literals, so the model cannot add a second statement (write CTEs like WITH ... DELETE are
# blocked by the read-only database connection). The closing ";" is optional: if it were
# required, a model that wants to stop early would be forced to keep writing until it
# happened to produce one.
GRAMMAR = r"""
root ::= think? answer
think ::= "<think>" ([^<] | "<" [^/])* "</think>" [ \n]*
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


SQL_NOISE = re.compile(
    r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|--[^\n]*|/\*.*?\*/",
    re.DOTALL,
)
# REPLACE only counts as a write in "REPLACE INTO": REPLACE(text, old, new) is a string function.
WRITE_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b|\bREPLACE\s+INTO\b",
    re.IGNORECASE,
)


def clean_sql(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1)
    return text.strip()


def _strip_sql_noise(sql):
    def replace(match):
        token = match.group(0)
        if token.startswith("'"):
            return "''"
        if token.startswith('"'):
            return '""'
        return " "

    return SQL_NOISE.sub(replace, sql).strip()


def is_read_query(sql):
    cleaned = _strip_sql_noise(sql)
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        return False
    if ";" in cleaned.rstrip(";").strip():
        return False
    return not WRITE_KEYWORDS.search(cleaned)


def run_sql(sql, max_rows=MAX_ROWS, timeout=QUERY_TIMEOUT):
    """Run one query on the read-only database. max_rows=None returns all rows."""
    db = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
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
    if any(None in row for row in rows):
        return ("The result contains NULL values. Exclude rows with missing values if they "
                "do not answer the question. If the query is correct, repeat it unchanged.")
    return None


def format_number(value):
    return f"{value:,.2f}".rstrip("0").rstrip(".") if isinstance(value, float) else f"{value:,}"


def amount_column(columns, rows):
    """Index of the last column of non-negative numbers that is not an id or a year, or None.
    The web page uses the same rule to decide which column to draw as bars."""
    for i in reversed(range(len(columns))):
        if not AMOUNT_EXCLUDED.search(columns[i]) and all(
                isinstance(row[i], (int, float)) and row[i] >= 0 for row in rows):
            return i
    return None


def describe_trend(labels, values):
    """E.g. 'rises from 2010 to 2012, then falls from 2012 to 2017'."""
    runs = []
    for i in range(1, len(values)):
        change = values[i] - values[i - 1]
        direction = "rises" if change > 0 else "falls" if change < 0 else "stays the same"
        if runs and runs[-1][0] == direction:
            runs[-1][2] = labels[i]
        else:
            runs.append([direction, labels[i - 1], labels[i]])
    if len(runs) > 4:
        return "goes up and down with no steady trend"
    return ", then ".join(f"{direction} from {start} to {end}" for direction, start, end in runs)


def result_facts(columns, rows, truncated=None):
    """Facts about a result that small models often get wrong when they work them out
    themselves. For rows in time order: trend, overall change, peak, low and the biggest
    rise and drop. For other rows: highest, lowest, the lead of the first over the second,
    and its share of the total. truncated says whether the result had more rows than these;
    if it is not known, a full MAX_ROWS rows are taken to mean that it had."""
    if len(rows) < 2 or len(columns) < 2:
        return []
    amount = amount_column(columns, rows)
    if amount is None:
        return []
    label = 1 if amount == 0 else 0
    values, labels = [row[amount] for row in rows], [row[label] for row in rows]
    whole = all(isinstance(v, int) for v in values)
    total = sum(values)
    if truncated is None:
        truncated = len(rows) == MAX_ROWS
    facts = [f"Based on the first {len(rows)} rows only"] if truncated else []

    def rows_with(value, limit=3):
        names = ["NULL" if l is None else str(l) for l, v in zip(labels, values) if v == value]
        more = f" and {len(names) - limit} more" if len(names) > limit else ""
        return ", ".join(names[:limit]) + more

    if max(values) == min(values):
        facts.append(f"Same value in every row: {format_number(values[0])}")
        if whole:
            facts.append(f"Total: {format_number(total)}")
        return facts

    in_time_order = all(isinstance(l, (int, float)) for l in labels) and all(
        a < b for a, b in zip(labels, labels[1:]))
    if in_time_order:
        first, last = values[0], values[-1]
        change = f" ({(last - first) / first:+.0%})" if first else ""
        facts.append(f"Trend: {describe_trend(labels, values)}")
        facts.append(f"Overall: from {format_number(first)} in {labels[0]} "
                     f"to {format_number(last)} in {labels[-1]}{change}")
        facts.append(f"Peak: {format_number(max(values))} in {rows_with(max(values))}")
        facts.append(f"Lowest: {format_number(min(values))} in {rows_with(min(values))}")
        steps = [(values[i] - values[i - 1], labels[i - 1], labels[i]) for i in range(1, len(values))]
        rise, drop = max(steps), min(steps)
        if rise[0] > 0:
            facts.append(f"Biggest rise: +{format_number(rise[0])} from {rise[1]} to {rise[2]}")
        if drop[0] < 0:
            facts.append(f"Biggest drop: {format_number(drop[0])} from {drop[1]} to {drop[2]}")
    else:
        facts.append(f"Highest: {rows_with(max(values))} ({format_number(max(values))})")
        facts.append(f"Lowest: {rows_with(min(values))} ({format_number(min(values))})")
        ranked = sorted(zip(values, labels), key=lambda pair: pair[0], reverse=True)
        (top, top_label), (second, second_label) = ranked[0], ranked[1]
        if top > second:
            facts.append(f"{top_label} is ahead of {second_label} by {format_number(top - second)}")
        if whole and total > 0:
            facts.append(f"{top_label} has {top / total:.0%} of the total of these {len(rows)} rows")
    if whole:
        facts.append(f"Total: {format_number(total)}")
    return facts


def answer_prompt(question, columns, rows):
    shown = rows[:ANSWER_ROWS]
    lines = [" | ".join(columns)]
    lines += [" | ".join("NULL" if value is None else str(value) for value in row) for row in shown]
    total = f"at least {len(rows)}" if len(rows) == MAX_ROWS else str(len(rows))
    # No count for a single row: "(1 rows)" above a count of 5 made qwen3:8b answer "1 book".
    if len(rows) == 1:
        count = ""
    elif len(shown) == len(rows):
        count = f" ({total} rows)"
    else:
        count = f" (first {len(shown)} of {total} rows)"
    return ANSWER_PROMPT.format(question=question, count=count, table="\n".join(lines))


def numbers_in(text):
    return {float(match.replace(",", "")) for match in NUMBER.findall(text) if match.strip(",")}


def rounded(value):
    return {round(value), round(value, 1), round(value, 2)}


def unknown_numbers(sentence, sources, rows):
    """Numbers in the sentence that appear neither in the sources (e.g. the question) nor in
    the result. Rounded values are accepted, and the number of rows if there are several."""
    found = numbers_in(" ".join(sources)) | ({len(rows)} if len(rows) > 1 else set())
    for row in rows:
        for value in row:
            found |= {float(value)} if isinstance(value, (int, float)) else numbers_in(str(value))
    allowed = set().union(*(rounded(value) for value in found))
    return sorted(n for n in numbers_in(sentence) if round(n, 2) not in allowed)


def single_number(rows):
    """The value of a result that is one number (a count, an average, ...), else None."""
    if len(rows) == 1 and len(rows[0]) == 1 and isinstance(rows[0][0], (int, float)):
        return rows[0][0]
    return None


def sentence_problems(sentence, question, rows):
    problems = []
    unknown = unknown_numbers(sentence, [question], rows)
    if unknown:
        numbers = ", ".join(format_number(n) for n in unknown)
        problems.append(f"Your answer contains numbers that are not in the result: {numbers}.")
    value = single_number(rows)
    if value is not None and not rounded(value) & numbers_in(sentence):
        problems.append(f"The result is {format_number(value)}, but your answer does not say so.")
    return problems


def answer_in_words(question, columns, rows):
    """Put a query result into one or two sentences. Returns the sentence and whether it passed
    the checks: every number in it is in the question or the result, and a result that is a
    single number appears in it."""
    messages = [{"role": "user", "content": answer_prompt(question, columns, rows)}]
    text, _ = ask_model(messages, use_grammar=False)
    problems = sentence_problems(text, question, rows)
    if problems:
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": NUMBER_RETRY.format(problems=" ".join(problems))}]
        text, _ = ask_model(messages, use_grammar=False)
        problems = sentence_problems(text, question, rows)
    value = single_number(rows)
    if problems and value is not None:
        return f"The answer is {format_number(value)}.", True
    return text, not problems


def answer(question, hints=True, few_shot=True, use_grammar=True, retries=2, refusal=None, execute=True):
    use_refusal = use_grammar if refusal is None else refusal
    prompt = PROMPT.format(
        refusal=REFUSAL_RULE if use_refusal else "",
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
            return {"sql": None, "refused": True, "error": MODEL_REFUSAL_MESSAGE, "attempts": attempt + 1}

        result = {"sql": sql, "refused": False, "attempts": attempt + 1}
        if not complete:
            result["error"] = CUT_OFF_MESSAGE
            problem = "Your answer was too long and was cut off. Answer with one short SQL query only."
        else:
            try:
                if execute:
                    result["columns"], result["rows"] = run_sql(sql)
                    problem = find_problem(result["rows"])
                else:
                    if not is_read_query(sql):
                        result["error"] = REFUSAL_MESSAGE
                        return result
                    run_sql(f"EXPLAIN QUERY PLAN {sql}")
                    problem = None
            except sqlite3.Error as error:
                result["error"] = str(error)
                problem = f"The query failed with this error: {error}."
                if "readonly" in str(error) or "one statement" in str(error):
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

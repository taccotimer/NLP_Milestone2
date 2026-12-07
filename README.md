# NLP Milestone 2 – Text-to-SQL over a book database

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3:8b
```

The model runs locally with `llama-cpp-python`; the weights are read from
Ollama's model folder. Choose another Ollama model with `MODEL=qwen2.5:7b`.

## API

```bash
python app.py
```

Open http://127.0.0.1:8000 for the web page, or call the API directly:

```bash
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "Who wrote The Great Gatsby?"}'
```

Returns the generated SQL and the result. Requests to change the database are
refused.

The web page shows the SQL first and only runs it after a click on
"Run query" (show-before-run). It uses two smaller endpoints:
`POST /generate` returns only the SQL, `POST /run` runs a `SELECT` read-only.

## How it works

1. **Schema with hints**: the prompt contains `data/schema.sql`, including
   comments on missing values, language codes and which table to use.
2. **Few-shot examples**: six question/SQL pairs from `data/few_shot.json`
   (not taken from the gold questions) show typical patterns.
3. **Grammar**: a GBNF grammar only lets the model write one `SELECT ...;`
   or the word `REFUSE`.
4. **Self-correction**: on an SQL error, an empty result or NULL values, the
   model gets the problem back and tries again (up to 2 retries).
5. **Read-only database**: the database is opened with `mode=ro`, so even a
   query that slips through cannot change anything.

## Database

`data/books.db` is a SQLite database built from
[goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k)
(CC BY-SA 4.0): the 10,000 most rated books on Goodreads.

| Table | Rows | Content |
|---|---|---|
| `books` | 10,000 | title, year, language, average rating, rating counts per star |
| `authors` | 5,841 | author names |
| `book_authors` | 13,209 | which author wrote which book |
| `tags` | 34,252 | user shelves and genres (e.g. `fantasy`, `classics`) |
| `book_tags` | 999,904 | tags per book with how often they were used |
| `ratings` | 231,949 | ratings (1–5) of the first 2,000 users |

Schema: `data/schema.sql`. Rebuild the database:

```bash
python scripts/build_db.py
```

## Evaluation

Generated queries are run and their results compared with the results of the
gold queries (row order and extra columns are ignored). Questions with odd ids
are the dev set used while improving the system, even ids are the test set.

```bash
python eval/evaluate.py --name my-run                 # dev set, all techniques
python eval/evaluate.py --name baseline --no-hints --no-few-shot --no-grammar --retries 0
python eval/evaluate.py --name final --split test
```

Results with `qwen3:8b` (`eval/results/summary.json`):

| Configuration | Dev accuracy | Test accuracy | Refusal rate | Latency (dev) |
|---|---|---|---|---|
| Baseline (plain prompt) | 64% | 68% | 0% | 1.25 s |
| + NOT NULL in schema | 68% | | 0% | 1.18 s |
| + schema hints | 68% | | 0% | 1.36 s |
| + few-shot examples | 80% | | 0% | 1.56 s |
| Schema hints + grammar with refusal | 72% | | 100% | 1.74 s |
| Schema hints + grammar + self-correction | 76% | 92% | 100% | 1.83 s |
| **All: hints + few-shot + grammar + self-correction** | **80%** | **88%** | **100%** | 3.1 s |

The test set has 25 questions, so one question is 4 percentage points: the
difference between 92% and 88% is a single question. One slow retry loop
(48 s) raises the average latency of the last row; its median is 1.7 s.

Latency is the average time per question on an Apple M4 Pro, including
retries. Cost is zero: the model runs locally.

The gold questions are not yet verified by hand.

## Gold questions

`data/gold_questions.json` holds 50 questions with SQL and 10 destructive
requests that must be refused. Show the result of every gold query:

```bash
python scripts/check_gold.py
```

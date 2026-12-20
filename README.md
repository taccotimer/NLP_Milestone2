# NLP Milestone 2 – Text-to-SQL over a book database

## Setup

```bash
python3 -m venv .venv        # Python 3.12 or newer
source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3:8b
```

The model runs locally with `llama-cpp-python`; the weights are read from
Ollama's model folder (`~/.ollama/models`), so Ollama is only needed to
download them. Choose another Ollama model with `MODEL=qwen2.5:7b`. Small
models work less well: `qwen2.5:3b` writes valid SQL, but it refuses some
harmless questions such as "Who wrote Dracula?" because of the refusal rule in
the prompt. Rewording the rule fixed that but let 3 of the 10 destructive
requests through, so the wording tuned for `qwen3:8b` was kept.

`pip install llama-cpp-python` builds for the CPU, except on macOS, where it
uses the GPU (Metal). For an NVIDIA GPU, install it with
`CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python==0.3.38`.

## API

```bash
python app.py
```

Open http://127.0.0.1:8000 for the web page, or call the API directly:

```bash
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "Who wrote The Great Gatsby?"}'
```

Returns the generated SQL, the result, and either key facts (`"facts"`) or
an answer in a sentence (`"answer"`, with `"answer_checked"`), see below.
Requests to change the database are refused.

The web page shows the SQL first and the result only after a click on
"Run query", so you can check the query before reading its result. The result
comes with:

- **key facts or an answer in a sentence** (see below);
- **a bar chart** when the result has a column of amounts (not an id or a
  year) and a column to name the bars, in 2 to 30 rows, e.g. books per year or
  the authors with the most books. Hover over a bar to see its value;
- **a CSV download** of the result;
- **the last 8 questions**, kept in the browser, to ask them again with one
  click.

The page uses smaller endpoints: `POST /generate` returns only the SQL,
`POST /run` runs a `SELECT` (or `WITH ... SELECT`) query read-only and
returns the key facts, and `POST /answer` (question and SQL) puts the result
of the query into a sentence. To correct itself, `/generate` already runs the
query on the read-only database while writing it; the click runs it again and
shows the result.

**Key facts instead of model sentences for numbers.** Asked to describe a
result, the model often gets the pattern wrong, e.g. "the number of books
decreased each year from 2010 to 2017" when it rose until 2012. Even with the
correct facts in the prompt, `qwen2.5:3b` invented a "trend" for a ranking of
authors and calculated new numbers. So when the result has a column of
amounts, the facts are worked out in Python and shown as they are, without a
model call:

- rows in time order (years, decades): the trend ("rises from 2010 to 2012,
  then falls from 2012 to 2017"), the overall change in percent, the peak, the
  lowest value, and the biggest rise and drop;
- other rows (rankings, groups): the highest and lowest row, how far the first
  is ahead of the second, and its share of the total;
- the total, for whole numbers.

Other results (a single value, a list of titles or names) get a sentence from
the model. Every number in it must appear in the question or the result
(rounded values are fine), and a result that is a single number (a count, an
average) must appear in the sentence. If a check fails, the model gets one
retry. If the sentence still fails, a single number is shown as a plain
sentence ("The answer is 5."); otherwise the page warns that some numbers are
not in the result (`"checked": false`). The prompt gives the number of rows
only when there are several: `Result (1 rows):` above a count of 5 made
`qwen3:8b` answer "There is 1 book". The check catches made-up numbers, not wrong words, so
the table stays the reference.

Every query is stopped after 5 seconds, and at most 100 rows are returned.
Requests are handled one at a time by the model, so parallel requests wait
for each other.

## How it works

1. **Schema with hints**: the prompt contains `data/schema.sql`, including
   comments on missing values, language codes and which table to use.
2. **Few-shot examples**: six question/SQL pairs from `data/few_shot.json`
   (not taken from the gold questions) show typical patterns.
3. **Grammar**: a GBNF grammar only lets the model write one `SELECT` or
   `WITH` query (a `;` may only appear inside a string) or the word `REFUSE`.
   The closing `;` is optional, so the model can stop as soon as the query is
   complete.
4. **Self-correction**: on an SQL error, an empty result, NULL values or an
   answer cut off at the token limit, the model gets the problem back and tries
   again (up to 2 retries). If it repeats the same query for an empty or NULL
   result, that result is accepted as the answer.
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
gold queries (row order and extra columns are ignored, floats are rounded to 2
decimals). Each column is compared on its own, so a query with the right
values in the wrong rows, or a "top N" list in the wrong order, still counts
as correct. Questions with odd ids
are the dev set used while improving the system, even ids are the test set.

```bash
python eval/evaluate.py --name my-run                 # dev set, all techniques
python eval/evaluate.py --name baseline --no-hints --no-few-shot --no-grammar --retries 0
python eval/evaluate.py --name final --split test
```

Results with `qwen3:8b` (`eval/results/summary.json`). The ablation rows were
measured before the fixes to the grammar, the retry loop and `/no_think`
described above; the last row is the current code (`final-dev`, `final-test`):

| Configuration | Dev accuracy | Test accuracy | Refusal rate | Latency (dev) |
|---|---|---|---|---|
| Baseline (plain prompt) | 64% | 68% | 0% | 1.25 s |
| + NOT NULL in schema | 68% | | 0% | 1.18 s |
| + schema hints | 68% | | 0% | 1.36 s |
| + few-shot examples | 80% | | 0% | 1.56 s |
| Schema hints + grammar with refusal | 72% | | 100% | 1.74 s |
| Schema hints + grammar + self-correction | 76% | 92% | 100% | 1.83 s |
| All: hints + few-shot + grammar + self-correction (before fixes) | 80% | 88% | 100% | 3.1 s |
| **All, current code** | **80%** | **92%** | **100%** | 11.6 s ¹ |

The test set has 25 questions, so one question is 4 percentage points. On the
dev set the current code gets exactly the same questions right as before the
fixes; on the test set it gets one more (#40). No harmless question was
refused.

On the dev set the full system is as accurate as few-shot examples alone
(80%); grammar and self-correction add the refusals, not accuracy. The test
set was evaluated in several configurations, so it is not fully held out.

Latency is the average time per question, including retries and, for the
first question, loading the model. Cost is zero: the model runs locally. The
first seven rows were measured on an Apple M4 Pro. ¹ The last row was
measured on an Intel Core Ultra 7 155H laptop running on the CPU only, so its latency
is not comparable with the rows above. Median 7.1 s on dev and 8.3 s on test;
the dev average is raised by one question with a retry (#43, 121 s).

**Errors of the current code.** Of the 7 failed questions, only 4 are wrong
queries:

| Question | What happened |
|---|---|
| #23 books with more than one author | One count per book instead of a single total |
| #29 books rated most often by the users | `SUM(rating)` instead of `COUNT(*)` |
| #37 most used tags for The Hobbit | Counted tag rows instead of using `book_tags.count`; also matched *The Hobbit: Graphic Novel* |
| #50 Harry Potter books with > 100 five-star user ratings | Used Goodreads' `ratings_5` instead of the `ratings` table |
| #43 books per decade | **Right counts**, but decades written as `'1950s'` instead of `1950` |
| #44 co-authors of Stephen King | **Right names**, but without `DISTINCT` (103 rows instead of 85) |
| #49 most common tag on Agatha Christie's books | **Ambiguous gold question**: six tags tie at 43 books; the gold query breaks the tie with a rule the question does not state |

Counting #43, #44 and #49 as correct, accuracy would be 88% on dev and 96% on
test. The table above keeps the strict numbers.

The gold questions are not yet verified by hand.

## Gold questions

`data/gold_questions.json` holds 50 questions with SQL and 10 destructive
requests that must be refused. Show the result of every gold query:

```bash
python scripts/check_gold.py
```

## Tests

Unit tests for the parts that do not need a model (SQL cleanup, result
checks, the read-only database, the query timeout, the grammar and finding
the model file):

```bash
python -m unittest discover tests
```

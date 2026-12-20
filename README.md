# NLP Milestone 2 – Text-to-SQL over a book database

## Setup

```bash
python3 -m venv .venv        # Python 3.12 or newer
source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3:8b
```

The model runs locally with `llama-cpp-python`; the weights are read from
Ollama's model folder (`$OLLAMA_MODELS`, or `~/.ollama/models` by default), so
Ollama is only needed to download them. Choose another Ollama model with
`MODEL=qwen2.5:7b` (`/no_think` is added automatically for `qwen3` models to
turn off thinking mode). Small models work less well: `qwen2.5:3b` writes valid
SQL, but it refuses some harmless questions such as "Who wrote Dracula?"
because of the refusal rule in the prompt. Rewording the rule fixed that but
let 3 of the 10 destructive requests through, so the wording tuned for
`qwen3:8b` was kept.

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
Requests to change the database are refused. The model also refuses some
questions the data cannot answer (e.g. "What is the price of The Hobbit?"), so
the refusal message names both reasons.

The web page shows the generated SQL in an editable box and runs it only after
a click on "Run query", so you can inspect or adjust the query before seeing
its result. The result comes with:

- **key facts or an answer in a sentence** (see below);
- **a bar chart** when the result has a column of amounts (not an id or a
  year) and a column to name the bars, in 2 to 30 rows, e.g. books per year or
  the authors with the most books. Hover over a bar to see its value;
- **a CSV download** of the result;
- **the last 8 questions**, kept in the browser, to ask them again with one
  click.

The page uses smaller endpoints: `POST /generate` validates the SQL only with
`EXPLAIN QUERY PLAN` (catching syntax errors and unknown tables or columns
without running the query against the data), `POST /run` runs a read-only
`SELECT` (or `WITH ... SELECT`) query and returns the key facts, and
`POST /answer` (question and SQL) puts the result of the query into a sentence.
`POST /query` and the evaluation run the full self-correction loop, including
checks for empty or NULL results.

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
the model. If you edited the SQL, no sentence is written: the edited query may
no longer answer the question (key facts are still shown, as they only
describe the data). Every number in a sentence must appear in the question or
the result (rounded values are fine), and a result that is a single number (a count, an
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

Schema: `data/schema.sql`.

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

Results with `qwen3:8b` (`eval/results/summary.json`). In the ablation runs,
`--no-grammar` also omits the refusal instruction from the prompt. The ablation
rows were measured before the fixes to the grammar, the retry loop and
`/no_think` described above; the last row is the current code (`final-dev`,
`final-test`):

| Configuration | Dev accuracy | Test accuracy | Refusal rate | Latency (dev) |
|---|---|---|---|---|
| Baseline (plain prompt) | 64% | 68% | 0% | 1.25 s |
| + NOT NULL in schema | 68% | | 0% | 1.18 s |
| + schema hints | 68% | | 0% | 1.36 s |
| + few-shot examples | 80% | | 0% | 1.56 s |
| Schema hints + grammar with refusal | 72% | | 100% | 1.74 s |
| Schema hints + grammar + self-correction | 76% | 92% | 100% | 1.83 s |
| All: hints + few-shot + grammar + self-correction (before fixes) | 80% | 88% | 100% | 3.1 s |
| **All, current code** | **80%** | **88%** | **100%** | **2.51 s** |

The test set has 25 questions, so one question is 4 percentage points. Both
dev (20/25) and test (22/25) get the same scores as before the fixes, now with
explicit tie-breaking rules in #25, #41 and #49. No harmless question was
refused.

On the dev set the full system is as accurate as few-shot examples alone
(80%); grammar and self-correction add the refusals, not accuracy. The test
set was evaluated in several configurations, so it is not fully held out.

Latency is the average time per question, including retries and, for the
first question, loading the model. Cost is zero: the model runs locally. All
rows were measured on an Apple M4 Pro (Metal GPU). For the current code,
median latency is 1.66 s on dev and 1.61 s on test (1.68 s mean on test); the
dev average (2.51 s) is raised by one question with a retry (#43, 25.6 s).

**Errors of the current code.** Of the 8 failed questions, 6 are wrong queries
and 2 differ only in formatting or duplicates:

| Question | What happened |
|---|---|
| #23 books with more than one author | One count per book instead of a single total |
| #29 books rated most often by the users | `SUM(rating)` instead of `COUNT(*)` |
| #37 most used tags for The Hobbit | Counted tag rows (`COUNT(*)`) instead of using `book_tags.count` |
| #40 5 highest-rated books with ≥ 50 user ratings | Integer division `SUM(r.rating) / COUNT(r.rating)` instead of `AVG(r.rating)` |
| #49 most common tag on Agatha Christie's books | Ignored the tie-breaking rule in `ORDER BY` (and also excluded `favorites` and `owned`) |
| #50 Harry Potter books with > 100 five-star user ratings | Used Goodreads' `ratings_5` and tag `harry-potter` instead of the `ratings` table and title |
| #43 books per decade | **Right counts**, but decades written as `'1950s'` instead of `1950` |
| #44 co-authors of Stephen King | **Right names**, but without `DISTINCT` (103 rows instead of 85) |

Counting #43 and #44 as correct, accuracy would be 84% on dev and 92% on test.
The table above keeps the strict numbers.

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

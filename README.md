# NLP Milestone 2 – Text-to-SQL over a book database

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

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

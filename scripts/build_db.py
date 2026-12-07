import csv
import sqlite3
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "data" / "source"
SCHEMA = ROOT / "data" / "schema.sql"
DB_PATH = ROOT / "data" / "books.db"

BASE_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
FILES = ["books.csv", "tags.csv", "book_tags.csv", "ratings.csv"]
MAX_USER_ID = 2000


def download():
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = SOURCE_DIR / name
        if not path.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(BASE_URL + name, path)


def read_csv(name):
    with open(SOURCE_DIR / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_int(value):
    return int(float(value)) if value else None


def build():
    DB_PATH.unlink(missing_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.executescript(SCHEMA.read_text())

    books = read_csv("books.csv")
    goodreads_to_book_id = {}
    authors = {}
    book_authors = []

    for book in books:
        book_id = int(book["book_id"])
        goodreads_to_book_id[book["goodreads_book_id"]] = book_id
        db.execute(
            "INSERT INTO books VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                book_id,
                book["title"],
                book["original_title"] or None,
                to_int(book["original_publication_year"]),
                book["language_code"] or None,
                float(book["average_rating"]),
                int(book["ratings_count"]),
                int(book["ratings_1"]),
                int(book["ratings_2"]),
                int(book["ratings_3"]),
                int(book["ratings_4"]),
                int(book["ratings_5"]),
            ),
        )
        for name in book["authors"].split(", "):
            author_id = authors.setdefault(name.strip(), len(authors) + 1)
            book_authors.append((book_id, author_id))

    db.executemany("INSERT INTO authors VALUES (?, ?)", [(i, n) for n, i in authors.items()])
    db.executemany("INSERT OR IGNORE INTO book_authors VALUES (?, ?)", book_authors)

    db.executemany(
        "INSERT INTO tags VALUES (?, ?)",
        [(int(t["tag_id"]), t["tag_name"]) for t in read_csv("tags.csv")],
    )
    db.executemany(
        "INSERT OR IGNORE INTO book_tags VALUES (?, ?, ?)",
        [
            (goodreads_to_book_id[r["goodreads_book_id"]], int(r["tag_id"]), max(int(r["count"]), 0))
            for r in read_csv("book_tags.csv")
        ],
    )

    db.executemany(
        "INSERT OR IGNORE INTO ratings VALUES (?, ?, ?)",
        [
            (int(r["user_id"]), int(r["book_id"]), int(r["rating"]))
            for r in read_csv("ratings.csv")
            if int(r["user_id"]) <= MAX_USER_ID
        ],
    )

    db.commit()
    db.execute("VACUUM")
    for table in ["books", "authors", "book_authors", "tags", "book_tags", "ratings"]:
        count = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"{table}: {count}")
    db.close()


if __name__ == "__main__":
    download()
    build()

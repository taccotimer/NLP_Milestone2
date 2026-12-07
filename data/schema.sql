CREATE TABLE books (
    book_id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    original_title TEXT,
    publication_year INTEGER,
    language_code TEXT,
    average_rating REAL,
    ratings_count INTEGER,
    ratings_1 INTEGER,
    ratings_2 INTEGER,
    ratings_3 INTEGER,
    ratings_4 INTEGER,
    ratings_5 INTEGER
);

CREATE TABLE authors (
    author_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE book_authors (
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    author_id INTEGER NOT NULL REFERENCES authors(author_id),
    PRIMARY KEY (book_id, author_id)
);

CREATE TABLE tags (
    tag_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE book_tags (
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    tag_id INTEGER NOT NULL REFERENCES tags(tag_id),
    count INTEGER NOT NULL,
    PRIMARY KEY (book_id, tag_id)
);

CREATE TABLE ratings (
    user_id INTEGER NOT NULL,
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    rating INTEGER NOT NULL,
    PRIMARY KEY (user_id, book_id)
);

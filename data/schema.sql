-- The 10,000 most rated books on Goodreads.
-- Return titles and names instead of ids.
CREATE TABLE books (
    book_id INTEGER PRIMARY KEY,
    title TEXT NOT NULL, -- Goodreads title, often with the series, e.g. 'Twilight (Twilight, #1)'; use LIKE when unsure
    original_title TEXT, -- NULL for 585 books
    publication_year INTEGER, -- year of first publication, negative for BC; NULL for 21 books, exclude NULL when sorting or comparing years
    language_code TEXT, -- e.g. 'eng', 'en-US', 'en-GB', 'en-CA', 'en' (all English), 'ara', 'fre', 'spa', 'ger'; NULL for 1,084 books
    average_rating REAL NOT NULL, -- average Goodreads rating from 1 to 5 over all Goodreads users
    ratings_count INTEGER NOT NULL, -- number of ratings on Goodreads; use this for "most ratings" or popularity
    ratings_1 INTEGER NOT NULL, -- number of 1-star ratings on Goodreads
    ratings_2 INTEGER NOT NULL,
    ratings_3 INTEGER NOT NULL,
    ratings_4 INTEGER NOT NULL,
    ratings_5 INTEGER NOT NULL -- number of 5-star ratings on Goodreads
);

CREATE TABLE authors (
    author_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE -- e.g. 'J.R.R. Tolkien', 'Stephen King'
);

-- A book can have several authors (also illustrators and translators).
CREATE TABLE book_authors (
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    author_id INTEGER NOT NULL REFERENCES authors(author_id),
    PRIMARY KEY (book_id, author_id)
);

-- Tags are shelves users put books on: genres like 'fantasy', 'classics', 'young-adult',
-- but also 'to-read', 'favorites', 'owned'. Names are lowercase with hyphens.
CREATE TABLE tags (
    tag_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE book_tags (
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    tag_id INTEGER NOT NULL REFERENCES tags(tag_id),
    count INTEGER NOT NULL, -- how many users put this book on this shelf
    PRIMARY KEY (book_id, tag_id)
);

-- Individual ratings of only 2,000 sample users (user_id 1 to 2000).
-- Use this table only for questions about users; for overall ratings use the books table.
CREATE TABLE ratings (
    user_id INTEGER NOT NULL,
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    rating INTEGER NOT NULL, -- 1 to 5 stars
    PRIMARY KEY (user_id, book_id)
);

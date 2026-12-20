"""Tests that run without a language model: python -m unittest discover tests"""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import text_to_sql
from evaluate import same_result
from llama_cpp import LlamaGrammar
from text_to_sql import (ANSWER_ROWS, MAX_ROWS, TIMEOUT_MESSAGE, amount_column, answer_prompt,
                         clean_sql, describe_trend, find_problem, is_read_query,
                         ollama_model_path, result_facts, run_sql, sentence_problems,
                         unknown_numbers)


class CleanSqlTest(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(clean_sql("  SELECT 1;\n"), "SELECT 1;")

    def test_code_fence(self):
        self.assertEqual(clean_sql("Here:\n```sql\nSELECT 1;\n```\nDone."), "SELECT 1;")

    def test_think_block(self):
        self.assertEqual(clean_sql("<think>\nhmm\n</think>\n\nSELECT 1;"), "SELECT 1;")


class FindProblemTest(unittest.TestCase):
    def test_ok(self):
        self.assertIsNone(find_problem([("Dune", 1965)]))

    def test_empty(self):
        self.assertIn("no rows", find_problem([]))

    def test_null(self):
        self.assertIn("NULL", find_problem([("Dune", None)]))


class AnswerPromptTest(unittest.TestCase):
    def test_small_result(self):
        prompt = answer_prompt("Who wrote Dune?", ["name"], [("Frank Herbert",)])
        self.assertIn("Question: Who wrote Dune?", prompt)
        self.assertIn("Result:\nname\nFrank Herbert", prompt)  # no "(1 rows)" to misread
        self.assertIn("Result (2 rows):", answer_prompt("q", ["n"], [(1,), (2,)]))

    def test_null_and_empty(self):
        self.assertIn("a | NULL", answer_prompt("q", ["x", "y"], [("a", None)]))
        self.assertIn("(0 rows)", answer_prompt("q", ["x"], []))

    def test_long_result_is_cut(self):
        rows = [(i,) for i in range(50)]
        prompt = answer_prompt("q", ["n"], rows)
        self.assertIn(f"first {ANSWER_ROWS} of 50 rows", prompt)
        self.assertNotIn("\n49", prompt)

    def test_result_at_row_limit(self):
        rows = [(i,) for i in range(MAX_ROWS)]
        self.assertIn(f"of at least {MAX_ROWS} rows", answer_prompt("q", ["n"], rows))


class ResultFactsTest(unittest.TestCase):
    YEARS = [(2010, 473), (2011, 556), (2012, 568), (2013, 518), (2014, 437)]

    def test_trend(self):
        self.assertEqual(describe_trend([1, 2, 3, 4], [5, 6, 6, 2]),
                         "rises from 1 to 2, then stays the same from 2 to 3, then falls from 3 to 4")
        self.assertEqual(describe_trend(list(range(7)), [1, 2, 1, 2, 1, 2, 1]),
                         "goes up and down with no steady trend")

    def test_amount_column_skips_ids_and_years(self):
        self.assertEqual(amount_column(["publication_year", "books"], self.YEARS), 1)
        self.assertIsNone(amount_column(["title", "publication_year"], [("Dune", 1965), ("It", 1986)]))
        self.assertIsNone(amount_column(["book_id", "title"], [(1, "Dune"), (2, "It")]))

    def test_facts_for_years(self):
        self.assertEqual(result_facts(["publication_year", "books"], self.YEARS), [
            "Trend: rises from 2010 to 2012, then falls from 2012 to 2014",
            "Overall: from 473 in 2010 to 437 in 2014 (-8%)",
            "Peak: 568 in 2012",
            "Lowest: 437 in 2014",
            "Biggest rise: +83 from 2010 to 2011",
            "Biggest drop: -81 from 2013 to 2014",
            "Total: 2,552",
        ])

    def test_facts_for_ranked_rows(self):
        rows = [("James Patterson", 98), ("Stephen King", 97), ("Nora Roberts", 65)]
        self.assertEqual(result_facts(["name", "books"], rows), [
            "Highest: James Patterson (98)",
            "Lowest: Nora Roberts (65)",
            "James Patterson is ahead of Stephen King by 1",
            "James Patterson has 38% of the total of these 3 rows",
            "Total: 260",
        ])

    def test_ties_and_floats(self):
        facts = result_facts(["title", "rating"], [("A", 4.61), ("B", 4.74), ("C", 4.61)])
        self.assertIn("Lowest: A, C (4.61)", facts)
        self.assertFalse(any(f.startswith("Total") or "of the total" in f for f in facts))

    def test_tie_at_the_top(self):
        facts = result_facts(["tag", "books"], [("mystery", 43), ("crime", 43), ("cozy", 10)])
        self.assertIn("Highest: mystery, crime (43)", facts)
        self.assertFalse(any("ahead of" in f for f in facts))

    def test_no_facts_without_amounts(self):
        self.assertEqual(result_facts(["title"], [("Dune",), ("It",)]), [])
        self.assertEqual(result_facts(["title", "publication_year"], [("Dune", 1965), ("It", 1986)]), [])

    def test_row_limit_is_mentioned(self):
        rows = [(f"book {i}", i) for i in range(MAX_ROWS)]
        self.assertEqual(result_facts(["title", "n"], rows)[0], f"Based on the first {MAX_ROWS} rows only")


class UnknownNumbersTest(unittest.TestCase):
    ROWS = [(2010, 473), (2012, 568), (2017, 11)]

    def test_numbers_from_result_and_question(self):
        sentence = "Between 2010 and 2017 the most books came out in 2012 (568), the fewest in 2017 (11)."
        self.assertEqual(unknown_numbers(sentence, ["from 2010 to 2017?"], self.ROWS), [])

    def test_decades_commas_and_rounding(self):
        rows = [(1990, 1360, 4.613)]
        self.assertEqual(unknown_numbers("In the 1990s, 1,360 books, rated 4.6.", [], rows), [])

    def test_made_up_numbers(self):
        self.assertEqual(unknown_numbers("A total of 1,052 books, 45% of them in 2012.", [], self.ROWS),
                         [45.0, 1052.0])

    def test_single_count_must_be_in_sentence(self):
        # qwen3:8b once answered "There is 1 book" for a count of 5
        question = "How many books are in the Lord of the Rings series?"
        self.assertEqual(len(sentence_problems("There is 1 book in the series.", question, [(5,)])), 2)
        self.assertEqual(sentence_problems("There are 5 books in the series.", question, [(5,)]), [])
        self.assertEqual(len(sentence_problems("There are many books.", question, [(5,)])), 1)

    def test_row_count_allowed_only_for_several_rows(self):
        self.assertEqual(unknown_numbers("1 book: Dune.", [], [("Dune",)]), [1.0])
        self.assertEqual(unknown_numbers("2 books: Dune and It.", [], [("Dune",), ("It",)]), [])

    def test_numbers_from_other_sources(self):
        self.assertEqual(unknown_numbers("A total of 1052 books.", ["Total: 1,052"], self.ROWS), [])


class SameResultTest(unittest.TestCase):
    def test_row_order_and_extra_columns_ignored(self):
        gold = [("a",), ("b",)]
        self.assertTrue(same_result(gold, [("b", 2), ("a", 1)]))

    def test_floats_rounded(self):
        self.assertTrue(same_result([(4.123,)], [(4.1249,)]))

    def test_different_row_count(self):
        self.assertFalse(same_result([("a",)], [("a",), ("b",)]))

    def test_missing_column(self):
        self.assertFalse(same_result([("a", 1)], [("a", 2)]))


class RunSqlTest(unittest.TestCase):
    def test_select(self):
        columns, rows = run_sql("SELECT COUNT(*) AS n FROM books")
        self.assertEqual(columns, ["n"])
        self.assertEqual(rows, [(10000,)])

    def test_max_rows(self):
        self.assertEqual(len(run_sql("SELECT book_id FROM books", max_rows=3)[1]), 3)
        self.assertEqual(len(run_sql("SELECT book_id FROM books", max_rows=None)[1]), 10000)

    def test_write_is_blocked(self):
        with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
            run_sql("WITH x AS (SELECT 1) DELETE FROM books")

    def test_second_statement_is_blocked(self):
        with self.assertRaises(sqlite3.Error):
            run_sql("SELECT 1; DROP TABLE books")

    def test_timeout(self):
        slow = "SELECT COUNT(*) FROM book_tags a, book_tags b"
        with self.assertRaisesRegex(sqlite3.OperationalError, TIMEOUT_MESSAGE):
            run_sql(slow, timeout=0.2)


class IsReadQueryTest(unittest.TestCase):
    def test_read(self):
        self.assertTrue(is_read_query("  select 1"))
        self.assertTrue(is_read_query("WITH x AS (SELECT 1) SELECT * FROM x"))

    def test_write(self):
        self.assertFalse(is_read_query("DELETE FROM books"))
        self.assertFalse(is_read_query("PRAGMA table_info(books)"))


class GrammarTest(unittest.TestCase):
    def test_grammar_compiles(self):
        LlamaGrammar.from_string(text_to_sql.GRAMMAR, verbose=False)


class OllamaModelPathTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        patcher = mock.patch.object(text_to_sql, "OLLAMA_DIR", self.dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def add_manifest(self, *parts):
        path = self.dir / "manifests" / "registry.ollama.ai" / Path(*parts)
        path.parent.mkdir(parents=True)
        layers = [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:abc"}]
        path.write_text(json.dumps({"layers": layers}))

    def test_name_and_tag(self):
        self.add_manifest("library", "qwen3", "8b")
        self.assertEqual(ollama_model_path("qwen3:8b"), self.dir / "blobs" / "sha256-abc")

    def test_default_tag_is_latest(self):
        self.add_manifest("library", "qwen3", "latest")
        self.assertEqual(ollama_model_path("qwen3"), self.dir / "blobs" / "sha256-abc")

    def test_user_namespace(self):
        self.add_manifest("someone", "model", "q4")
        self.assertEqual(ollama_model_path("someone/model:q4"), self.dir / "blobs" / "sha256-abc")

    def test_missing_model(self):
        with self.assertRaisesRegex(FileNotFoundError, "ollama pull"):
            ollama_model_path("missing:1b")


if __name__ == "__main__":
    unittest.main()

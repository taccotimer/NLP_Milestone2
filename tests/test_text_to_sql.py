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
from text_to_sql import (TIMEOUT_MESSAGE, clean_sql, find_problem, is_read_query,
                         ollama_model_path, run_sql)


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

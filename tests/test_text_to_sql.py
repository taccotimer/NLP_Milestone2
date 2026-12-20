"""Tests that run without a language model: python -m unittest discover tests"""
import json
import re
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import app as app_module
import text_to_sql
from evaluate import same_result
from fastapi.testclient import TestClient
from llama_cpp import LlamaGrammar
from text_to_sql import (CUT_OFF_MESSAGE, MAX_ROWS, REFUSAL_MESSAGE, TIMEOUT_MESSAGE,
                         answer, clean_sql, find_problem, is_read_query,
                         ollama_model_path, run_sql)


def validate_gbnf(grammar_text):
    """Basic GBNF validator (LlamaGrammar.from_string in 0.3.38 does not parse GBNF)."""
    rules = {}
    for line in grammar_text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^([a-zA-Z0-9_-]+)\s*::=\s*(.+)$", line)
        if not match:
            raise ValueError(f"Invalid GBNF rule: {line!r}")
        name, expr = match.groups()
        rules[name] = expr

    if "root" not in rules:
        raise ValueError("Missing 'root' rule")

    token_re = re.compile(
        r'"(?:\\.|[^"\\])*"'       # string literal
        r'|\[(?:\^)?(?:\\.|[^\]\\])+\]'  # character class
        r'|[()|*+?]'               # operators
        r'|[a-zA-Z][a-zA-Z0-9_-]*' # rule reference
        r'|\s+'                    # whitespace
    )
    for name, expr in rules.items():
        pos = 0
        depth = 0
        while pos < len(expr):
            m = token_re.match(expr, pos)
            if not m:
                raise ValueError(f"Invalid GBNF token in {name!r} at {expr[pos:]!r}")
            tok = m.group(0)
            pos = m.end()
            if tok.isspace() or tok[0] in '"[*+?|':
                continue
            if tok == "(":
                depth += 1
            elif tok == ")":
                depth -= 1
                if depth < 0:
                    raise ValueError(f"Unbalanced ')' in {name!r}")
            elif tok not in rules:
                raise ValueError(f"Undefined rule {tok!r} referenced in {name!r}")
        if depth != 0:
            raise ValueError(f"Unbalanced '(' in {name!r}")
    return rules


class CleanSqlTest(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(clean_sql("  SELECT 1;\n"), "SELECT 1;")

    def test_code_fence(self):
        self.assertEqual(clean_sql("Here:\n```sql\nSELECT 1;\n```\nDone."), "SELECT 1;")
        self.assertEqual(clean_sql("```SQL\nSELECT 1;\n```"), "SELECT 1;")

    def test_think_block(self):
        self.assertEqual(clean_sql("<think>\nhmm\n</think>\n\nSELECT 1;"), "SELECT 1;")
        self.assertEqual(clean_sql("<think>\ncut off mid thought"), "")


class FindProblemTest(unittest.TestCase):
    def test_ok(self):
        self.assertIsNone(find_problem([("Dune", 1965)]))

    def test_empty(self):
        self.assertIn("no rows", find_problem([]))

    def test_null_first_row(self):
        self.assertIn("NULL", find_problem([("Dune", None)]))

    def test_null_later_row(self):
        self.assertIn("NULL", find_problem([("Dune", 1965), ("Unknown", None)]))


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

    def test_duplicate_gold_column_requires_matching_multiplicity(self):
        self.assertFalse(same_result([("a", "a")], [("a",)]))
        self.assertTrue(same_result([("a", "a")], [("a", "a")]))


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
        self.assertTrue(is_read_query("SELECT 1;"))
        self.assertTrue(is_read_query("WITH x AS (SELECT 1) SELECT * FROM x"))
        self.assertTrue(is_read_query("-- comment\nSELECT 1"))
        self.assertTrue(is_read_query("/* block */ SELECT 1"))
        self.assertTrue(is_read_query("SELECT title FROM books WHERE title = 'Delete; -- Drop'"))

    def test_write(self):
        self.assertFalse(is_read_query("DELETE FROM books"))
        self.assertFalse(is_read_query("PRAGMA table_info(books)"))
        self.assertFalse(is_read_query("WITH x AS (SELECT 1) DELETE FROM books"))
        self.assertFalse(is_read_query("SELECT 1; DROP TABLE books"))
        self.assertFalse(is_read_query("SELECTION"))


class GrammarTest(unittest.TestCase):
    def test_grammar_validates(self):
        LlamaGrammar.from_string(text_to_sql.GRAMMAR, verbose=False)
        rules = validate_gbnf(text_to_sql.GRAMMAR)
        self.assertIn("think", rules)
        self.assertIn("query", rules)

    def test_validator_rejects_broken_grammar(self):
        with self.assertRaises(ValueError):
            validate_gbnf("root ::= undefined_rule")
        with self.assertRaises(ValueError):
            validate_gbnf('root ::= "unclosed')


class AnswerTest(unittest.TestCase):
    def test_refusal(self):
        with mock.patch.object(text_to_sql, "ask_model", return_value=("REFUSE", True)):
            result = answer("Delete all books")
        self.assertTrue(result["refused"])
        self.assertIsNone(result["sql"])
        self.assertEqual(result["error"], REFUSAL_MESSAGE)

    def test_retry_after_cutoff(self):
        side_effect = [
            ("SELECT COUNT(*) FROM", False),
            ("SELECT COUNT(*) FROM books", True),
        ]
        with mock.patch.object(text_to_sql, "ask_model", side_effect=side_effect):
            result = answer("How many books?", retries=2)
        self.assertEqual(result["attempts"], 2)
        self.assertNotIn("error", result)
        self.assertEqual(result["rows"], [(10000,)])

    def test_cutoff_error_preserved_after_all_retries(self):
        with mock.patch.object(text_to_sql, "ask_model", return_value=("SELECT *", False)):
            result = answer("How many books?", retries=1)
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["error"], CUT_OFF_MESSAGE)

    def test_repeat_unchanged_accepts_empty_result(self):
        sql = "SELECT title FROM books WHERE title = 'No Such Book Exists'"
        with mock.patch.object(text_to_sql, "ask_model", return_value=(sql, True)) as mocked:
            result = answer("Find nonexistent book", retries=2)
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(result["rows"], [])
        self.assertNotIn("error", result)

    def test_multi_statement_stops_without_retry(self):
        with mock.patch.object(text_to_sql, "ask_model", return_value=("SELECT 1; DROP TABLE books", True)) as mocked:
            result = answer("Drop table", use_grammar=False, retries=2)
        self.assertEqual(mocked.call_count, 1)
        self.assertIn("one statement", result["error"])

    def test_dry_run_validates_without_executing_data(self):
        sql = "SELECT title FROM books WHERE title = 'No Such Book Exists'"
        with mock.patch.object(text_to_sql, "ask_model", return_value=(sql, True)) as mocked:
            result = answer("Find nonexistent book", retries=2, execute=False)
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(result["sql"], sql)
        self.assertNotIn("rows", result)
        self.assertNotIn("error", result)

    def test_dry_run_retries_on_schema_error(self):
        side_effect = [
            ("SELECT nonexistent_col FROM books", True),
            ("SELECT title FROM books LIMIT 1", True),
        ]
        with mock.patch.object(text_to_sql, "ask_model", side_effect=side_effect):
            result = answer("Show one title", retries=2, execute=False)
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["sql"], "SELECT title FROM books LIMIT 1")
        self.assertNotIn("error", result)

    def test_dry_run_blocks_write_cte(self):
        sql = "WITH x AS (SELECT 1) DELETE FROM books"
        with mock.patch.object(text_to_sql, "ask_model", return_value=(sql, True)) as mocked:
            result = answer("Delete books", retries=2, execute=False)
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(result["error"], REFUSAL_MESSAGE)


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app_module.app)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_generate_propagates_non_refusal_error(self):
        failed = {"sql": "SELECT *", "refused": False, "attempts": 3, "error": CUT_OFF_MESSAGE}
        with mock.patch.object(app_module, "answer", return_value=failed) as mocked:
            response = self.client.post("/generate", json={"question": "test"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["error"], CUT_OFF_MESSAGE)
        mocked.assert_called_once_with("test", execute=False)

    def test_query_runs_with_execute_true(self):
        ok = {"sql": "SELECT 1", "refused": False, "attempts": 1, "columns": ["1"], "rows": [(1,)]}
        with mock.patch.object(app_module, "answer", return_value=ok) as mocked:
            response = self.client.post("/query", json={"question": "test"})
        self.assertEqual(response.status_code, 200)
        mocked.assert_called_once_with("test", execute=True)

    def test_generate_rejects_blank_question(self):
        response = self.client.post("/generate", json={"question": "   "})
        self.assertEqual(response.status_code, 422)

    def test_generate_missing_model_returns_503(self):
        with mock.patch.object(app_module, "answer", side_effect=FileNotFoundError("Model not found")):
            response = self.client.post("/generate", json={"question": "How many books?"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("Model not found", response.json()["detail"])

    def test_run_truncated_flag(self):
        exact = self.client.post("/run", json={"sql": f"SELECT book_id FROM books LIMIT {MAX_ROWS}"}).json()
        self.assertEqual(len(exact["rows"]), MAX_ROWS)
        self.assertFalse(exact["truncated"])

        more = self.client.post("/run", json={"sql": f"SELECT book_id FROM books LIMIT {MAX_ROWS + 1}"}).json()
        self.assertEqual(len(more["rows"]), MAX_ROWS)
        self.assertTrue(more["truncated"])

    def test_run_refuses_write_cte(self):
        response = self.client.post("/run", json={"sql": "WITH x AS (SELECT 1) DELETE FROM books"}).json()
        self.assertEqual(response["error"], REFUSAL_MESSAGE)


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

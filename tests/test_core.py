import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from veriananalyst.agent import VeriAnalyst
from veriananalyst.config import load_settings
from veriananalyst.database import (build_sample_db, execute_readonly, extract_sql, read_schema,
                                    validate_sql)
from veriananalyst.demo import DemoLLM
from veriananalyst.embeddings import HashEmbedder
from veriananalyst.evaluate import run_eval
from veriananalyst.golden import GOLDEN
from veriananalyst.llm import GEMINI_BASE_URL, LLMError, _retry, get_llm
from veriananalyst.vectorstore import ChromaStore, Retriever, chroma_is_usable, make_store

GOOD = GOLDEN[1]["sql"]          # total revenue (completed orders only)


class ScriptedLLM:
    """Returns queued replies per purpose; repeats the last one when the queue runs out."""

    def __init__(self, generate, verify=('{"ok": true, "reason": "fine"}',), answer="scripted answer"):
        self.q = {"generate": list(generate), "verify": list(verify), "answer": [answer]}
        self.calls = []

    def complete(self, purpose, system, user):
        self.calls.append(purpose)
        queue = self.q[purpose]
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = build_sample_db(Path(cls.tmp.name) / "t.db")
        cls.settings = load_settings(db_path=cls.db, provider="demo", embedder="hash",
                                     vector_store="simple", max_attempts=3)
        cls.retriever = Retriever(cls.db, "hash", "simple", 4)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def agent(self, llm):
        return VeriAnalyst(self.settings, llm, self.retriever)

    def count(self, table):
        return execute_readonly(self.db, f"SELECT COUNT(*) FROM {table}").rows[0][0]


class TestDatabase(Base):
    def test_sample_db(self):
        names = {t.name for t in read_schema(self.db)}
        self.assertEqual(names, {"customers", "products", "orders", "order_items"})
        self.assertEqual(self.count("customers"), 40)

    def test_writes_are_blocked(self):
        before = self.count("customers")
        for sql in ("DELETE FROM customers", "DROP TABLE customers", "UPDATE customers SET city='x'",
                    "INSERT INTO products VALUES (99,'x','x',1)", "SELECT 1; DELETE FROM customers",
                    "WITH x AS (SELECT 1) DELETE FROM customers", "PRAGMA writable_schema=1"):
            self.assertFalse(execute_readonly(self.db, sql).ok, sql)
        self.assertEqual(self.count("customers"), before)

    def test_validate_and_extract(self):
        self.assertFalse(validate_sql("DROP TABLE x")[0])
        self.assertFalse(validate_sql("")[0])
        self.assertTrue(validate_sql("-- note\nSELECT 1")[0])
        self.assertTrue(validate_sql("with a as (select 1) select * from a")[0])
        self.assertEqual(extract_sql("Sure!\n```sql\nSELECT 1;\n```\nHope it helps"), "SELECT 1")
        self.assertEqual(extract_sql("SELECT ';' AS x; DROP TABLE y"), "SELECT ';' AS x")
        self.assertEqual(extract_sql("Here is the query with filters:\nSELECT 42 AS n"), "SELECT 42 AS n")

    def test_row_limit_and_timeout(self):
        res = execute_readonly(self.db, "SELECT * FROM order_items", max_rows=5)
        self.assertTrue(res.ok and res.truncated and len(res.rows) == 5)
        slow = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) "
                "SELECT COUNT(*) FROM c")
        self.assertFalse(execute_readonly(self.db, slow, timeout_s=0.3).ok)


class TestRetrieval(Base):
    def test_embedder_is_deterministic(self):
        e = HashEmbedder()
        self.assertEqual(e.embed(["total revenue"]), e.embed(["total revenue"]))

    def test_revenue_rule_is_retrieved(self):
        ids = [h.id for h in self.retriever.retrieve("What is the total revenue?")]
        self.assertIn("rule:0", ids)

    def test_auto_store_is_usable(self):
        store = make_store("auto", HashEmbedder())
        self.assertEqual(store.name, "simple")
        store.add(["a", "b"], ["revenue of completed orders", "city of customer"], [{"k": "x"}, {"k": "x"}])
        self.assertEqual(store.query("revenue", 1)[0].id, "a")

    @unittest.skipUnless(
        importlib.util.find_spec("chromadb") and os.getenv("RUN_CHROMA_TESTS") == "1" and chroma_is_usable(),
        "set RUN_CHROMA_TESTS=1 to probe optional chromadb backend",
    )
    def test_chroma_store(self):
        store = ChromaStore(HashEmbedder())
        store.add(["a", "b"], ["revenue of completed orders", "city of customer"], [{"k": "x"}, {"k": "x"}])
        self.assertEqual(store.query("revenue", 1)[0].id, "a")


class TestAgentLoop(Base):
    def test_self_corrects_after_execution_error(self):
        res = self.agent(DemoLLM()).ask("What is the total revenue?")
        self.assertEqual(res.status, "verified")
        self.assertEqual([a.outcome for a in res.attempts], ["exec_error", "accepted"])
        self.assertEqual(res.rows, execute_readonly(self.db, GOOD).rows)

    def test_gives_up_after_max_attempts(self):
        res = self.agent(ScriptedLLM(["SELECT nope FROM orders"])).ask("anything")
        self.assertEqual(res.status, "failed")
        self.assertEqual(len(res.attempts), 3)
        self.assertIn("could not produce", res.answer)

    def test_unsafe_sql_never_runs(self):
        before = self.count("orders")
        llm = ScriptedLLM(["DROP TABLE orders", "WITH x AS (SELECT 1) DELETE FROM orders", GOOD])
        res = self.agent(llm).ask("total revenue")
        self.assertEqual([a.outcome for a in res.attempts], ["static_reject", "exec_error", "accepted"])
        self.assertEqual(res.status, "verified")
        self.assertEqual(self.count("orders"), before)

    def test_auditor_rejection_triggers_retry(self):
        llm = ScriptedLLM([GOOD, GOOD], verify=['{"ok": false, "reason": "wrong metric"}',
                                                '{"ok": true, "reason": "good"}'])
        res = self.agent(llm).ask("total revenue")
        self.assertEqual([a.outcome for a in res.attempts], ["verifier_reject", "accepted"])
        self.assertEqual(res.status, "verified")

    def test_persistent_auditor_rejection_ends_unverified(self):
        llm = ScriptedLLM([GOOD], verify=['{"ok": false, "reason": "still wrong"}'])
        res = self.agent(llm).ask("total revenue")
        self.assertEqual(len(res.attempts), 3)
        self.assertEqual(res.status, "unverified")
        self.assertTrue(res.rows)

    def test_empty_result_retries_then_accepts_if_model_confirms(self):
        empty = "SELECT * FROM orders WHERE status = 'zzz'"
        res = self.agent(ScriptedLLM([empty])).ask("orders with status zzz")
        self.assertEqual([a.outcome for a in res.attempts], ["suspicious", "accepted"])
        self.assertTrue(any("confirmed" in n for n in res.notes))

    def test_empty_result_fixed_on_retry(self):
        res = self.agent(ScriptedLLM(["SELECT * FROM orders WHERE status='zzz'",
                                      "SELECT * FROM orders LIMIT 2"])).ask("some orders")
        self.assertEqual(res.status, "verified")
        self.assertEqual(len(res.rows), 2)

    def test_llm_error_is_reported_not_raised(self):
        res = self.agent(ScriptedLLM([LLMError("bad key")])).ask("hi")
        self.assertEqual(res.status, "error")
        self.assertIn("bad key", res.answer)

    def test_retry_stops_immediately_on_billing_error(self):
        calls = 0

        def fail_billing():
            nonlocal calls
            calls += 1
            raise RuntimeError("Error code: 400 - Your credit balance is too low")

        with self.assertRaises(LLMError):
            _retry(fail_billing, tries=3)
        self.assertEqual(calls, 1)

    def test_provider_selection_supports_gemini_and_ollama(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-gem-key"}, clear=True):
            llm = get_llm(load_settings(provider="gemini"))
            self.assertEqual(llm.name, "gemini")
            self.assertEqual(str(llm.client.base_url).rstrip("/"), GEMINI_BASE_URL.rstrip("/"))
            auto_llm = get_llm(load_settings(provider="auto"))
            self.assertEqual(auto_llm.name, "gemini")

        with mock.patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://ollama:11434"}, clear=True):
            llm = get_llm(load_settings(provider="ollama"))
            self.assertEqual(llm.name, "ollama")
            self.assertEqual(str(llm.client.base_url).rstrip("/"), "http://ollama:11434/v1")
            auto_llm = get_llm(load_settings(provider="auto"))
            self.assertEqual(auto_llm.name, "ollama")

    def test_verifier_receives_context_and_fast_answer_skips_llm(self):
        seen = {}

        class SpyLLM(ScriptedLLM):
            def complete(self, purpose, system, user):
                seen[purpose] = user
                return super().complete(purpose, system, user)

        llm = SpyLLM([GOOD])
        res = self.agent(llm).ask("What is the total revenue?")
        self.assertEqual(res.status, "verified")
        self.assertIn("RELEVANT SCHEMA & BUSINESS RULES", seen["verify"])
        self.assertNotIn("answer", llm.calls)
        self.assertGreaterEqual(res.total_ms, 0.0)
        self.assertEqual(res.llm_calls, 2)

    def test_query_cache_hits_and_clears(self):
        llm = ScriptedLLM([GOOD])
        agent = self.agent(llm)
        first = agent.ask("What is the total revenue?")
        second = agent.ask("  what is the total revenue? ")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(second.llm_calls, 0)
        self.assertEqual(len(llm.calls), 2)
        agent.clear_cache()
        third = agent.ask("What is the total revenue?")
        self.assertFalse(third.cache_hit)

    def test_unparsable_auditor_reply_does_not_loop_forever(self):
        res = self.agent(ScriptedLLM([GOOD], verify=["not json at all"])).ask("total revenue")
        self.assertEqual(len(res.attempts), 1)
        self.assertEqual(res.status, "verified")

    def test_empty_question(self):
        self.assertEqual(self.agent(DemoLLM()).ask("   ").status, "error")

    def test_to_dict_is_json_serialisable(self):
        import json
        json.dumps(self.agent(DemoLLM()).ask("How many customers are there?").to_dict())


class TestEvaluation(Base):
    def test_demo_eval_matches_reference(self):
        report = run_eval(self.agent(DemoLLM()))
        self.assertEqual(report["summary"]["matched"], report["summary"]["total"])
        self.assertGreater(report["summary"]["needed_correction"], 0)


if __name__ == "__main__":
    unittest.main()

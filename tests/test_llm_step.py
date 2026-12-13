"""Offline tests of the LLM step: guards, JSON parsing, timeout fallback, cache, call cap. No network.

    python3 -I -m unittest discover -s tests -v        (from the llm_trial folder)
"""
from __future__ import annotations

import json
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import llm_step as L  # noqa: E402

SID = "05_2026-09-28_latest"
PASSAGES = [
    L.Passage("P1", "row", "Regular Certificates | 12 Month: 3.88% dividend rate, 3.95% APY (effective 2026-09-01)",
              "https://example.org/rates", SID, "2026-09-01"),
    L.Passage("P2", "prose", "The lost debit card replacement fee is $10.00 per card.", "https://example.org/fees", SID, ""),
    L.Passage("P3", "prose", "Old news: the 12-month special paid 4.50% APY.", "https://example.org/news/x", SID, "2026-10-15"),
    L.Passage("P4", "prose", "An older crawl said 3.50% APY.", "https://example.org/old", "04_2026-08-27_rebaseline", ""),
]
INFO = {"sid": SID, "taken": "2026-09-28", "as_of": "2026-09-28", "unknown_words": []}


def reply(d: dict, stop="end_turn"):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(d))], stop_reason=stop,
                           usage=SimpleNamespace(input_tokens=1000, output_tokens=50))


class ScriptedClient:
    def __init__(self, fn, delay=0.0):
        self.fn, self.delay, self.calls = fn, delay, 0
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kw):
        self.calls += 1
        self.last = kw
        if self.delay:
            time.sleep(self.delay)
        return self.fn(kw)


GOOD = {"decision": "answer", "answer": "The 12-month certificate earns 3.95% APY.", "confident": True,
        "passage_ids": ["P1"], "quote": "12 Month: 3.88% dividend rate, 3.95% APY"}
REFUSAL = L.Answer(text="I'm not able to confirm that from the website. Please contact Dupaco.", confident=False)


def step(client, **cfg):
    c = L.Config(enable=True, **cfg)
    return L.LLMStep(c, retriever=lambda q, a: (list(PASSAGES), dict(INFO)), client=client)


class Guards(unittest.TestCase):
    def check(self, **over):
        return L.check_guards(dict(GOOD, **over), PASSAGES, SID, "2026-09-28", "What is the 12-month certificate APY?")

    def test_good_answer_passes(self):
        self.assertEqual(self.check(), (True, "ok"))

    def test_number_not_in_cited_passage(self):
        self.assertEqual(self.check(answer="It earns 4.10% APY.")[1], "number_not_in_passages")

    def test_number_only_in_uncited_passage(self):
        self.assertEqual(self.check(answer="The fee is $10.00.")[1], "number_not_in_passages")

    def test_number_from_question_allowed(self):
        ok, _ = L.check_guards(dict(GOOD, answer="On $5,000 the 12-month certificate earns 3.95% APY."), PASSAGES,
                               SID, "2026-09-28", "What APY would $5,000 earn in a 12-month certificate?")
        self.assertTrue(ok)
        self.assertFalse(self.check(answer="On $5,000 it earns 3.95% APY.")[0])

    def test_formatting_variants_match_by_value(self):
        ok, _ = L.check_guards(dict(GOOD, answer="The fee is $10 per card.", passage_ids=["P2"],
                                    quote="replacement fee is $10.00 per card"), PASSAGES, SID, None, "lost card fee?")
        self.assertTrue(ok)

    def test_quote_must_be_verbatim(self):
        self.assertEqual(self.check(quote="12 Month certificates pay 3.95% APY")[1], "quote_not_found")

    def test_quote_with_ellipsis_and_typography(self):
        ok, _ = self.check(quote="Regular Certificates … 3.95% APY")
        self.assertTrue(ok)

    def test_missing_quote(self):
        self.assertEqual(self.check(quote="")[1], "no_quote")

    def test_unknown_passage_id(self):
        self.assertEqual(self.check(passage_ids=["P9"])[1], "unknown_passage_id")

    def test_no_citation(self):
        self.assertEqual(self.check(passage_ids=[])[1], "no_citation")

    def test_wrong_snapshot(self):
        self.assertEqual(self.check(passage_ids=["P4"], quote="An older crawl said", answer="3.50% APY")[1],
                         "wrong_snapshot")

    def test_dated_after_as_of(self):
        self.assertEqual(self.check(passage_ids=["P3"], quote="12-month special paid 4.50% APY",
                                    answer="It paid 4.50% APY.")[1], "after_as_of")

    def test_empty_answer(self):
        self.assertEqual(self.check(answer="")[1], "empty_answer")


class Parsing(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(L.parse_json(json.dumps(GOOD))["passage_ids"], ["P1"])

    def test_fenced_and_chatty(self):
        self.assertIsNotNone(L.parse_json("```json\n%s\n```" % json.dumps(GOOD)))
        self.assertIsNotNone(L.parse_json("Here you go: %s thanks" % json.dumps(GOOD)))

    def test_garbage_and_bad_fields(self):
        self.assertIsNone(L.parse_json("not json"))
        self.assertIsNone(L.parse_json(json.dumps(dict(GOOD, decision="maybe"))))
        self.assertIsNone(L.parse_json(json.dumps(dict(GOOD, confident="yes"))))
        self.assertIsNone(L.parse_json(json.dumps(dict(GOOD, passage_ids="P1"))))

    def test_refusal_and_truncation_stop_reasons(self):
        self.assertIsNone(L.parse_response(reply(GOOD, stop="refusal")))
        self.assertIsNone(L.parse_response(reply(GOOD, stop="max_tokens")))
        self.assertIsNotNone(L.parse_response(reply(GOOD)))

    def test_request_shape(self):
        kw = L.build_request(L.Config(), "hi")
        self.assertNotIn("temperature", kw)
        self.assertEqual(kw["model"], "claude-haiku-5-5")
        self.assertEqual(kw["thinking"], {"type": "disabled"})
        self.assertEqual(kw["output_config"]["effort"], "low")
        self.assertEqual(kw["output_config"]["format"]["type"], "json_schema")
        self.assertEqual(kw["messages"][-1]["role"], "user")


class Flow(unittest.TestCase):
    def test_accepted_answer_builds_sources(self):
        c = ScriptedClient(lambda kw: reply(GOOD))
        s = step(c)
        out = s.improve("What is the 12-month certificate APY?", None, REFUSAL)
        self.assertEqual(out.text, GOOD["answer"])
        self.assertEqual([x.url for x in out.sources], ["https://example.org/rates"])
        self.assertEqual(out.sources[0].snapshot_id, SID)
        self.assertEqual(out.sources[0].quote, GOOD["quote"])
        self.assertEqual(s.stats["accepted"], 1)
        self.assertEqual(s.stats["input_tokens"], 1000)

    def test_guard_failure_falls_back(self):
        c = ScriptedClient(lambda kw: reply(dict(GOOD, answer="It earns 9.99% APY.")))
        s = step(c)
        self.assertIs(s.improve("q?", None, REFUSAL), REFUSAL)
        self.assertEqual(s.stats["guard_fail"], {"number_not_in_passages": 1})

    def test_keep_draft_and_refuse_return_rules_answer(self):
        for d in ("keep_draft", "refuse"):
            c = ScriptedClient(lambda kw, d=d: reply({"decision": d, "answer": "", "confident": False,
                                                      "passage_ids": [], "quote": ""}))
            self.assertIs(step(c).improve("q?", None, REFUSAL), REFUSAL)

    def test_confident_rules_answer_not_sent(self):
        c = ScriptedClient(lambda kw: reply(GOOD))
        ok = L.Answer(text="The 12-month certificate earns 3.95% APY.", confident=True)
        self.assertIs(step(c).improve("q?", None, ok), ok)
        self.assertEqual(c.calls, 0)
        step(c, verify=True).improve("q?", None, ok)
        self.assertEqual(c.calls, 1)

    def test_timeout_falls_back_within_deadline(self):
        c = ScriptedClient(lambda kw: reply(GOOD), delay=0.6)
        s = step(c, timeout_s=0.1)
        t = time.time()
        out = s.improve("q?", None, REFUSAL)
        self.assertLess(time.time() - t, 0.4)
        self.assertIs(out, REFUSAL)
        self.assertEqual(s.stats["timeouts"], 1)
        s.pool.shutdown(wait=True)                   # the late reply still has its tokens counted
        self.assertEqual(s.stats["late_responses"], 1)
        self.assertEqual(s.stats["input_tokens"], 1000)

    def test_client_error_falls_back_and_fatal_disables(self):
        class AuthenticationError(Exception):
            pass

        def boom(kw):
            raise AuthenticationError("bad key")
        c = ScriptedClient(boom)
        s = step(c)
        self.assertIs(s.improve("q1?", None, REFUSAL), REFUSAL)
        self.assertIs(s.improve("q2?", None, REFUSAL), REFUSAL)
        self.assertEqual(c.calls, 1)
        self.assertIn("AuthenticationError", s.stats["disabled"])

    def test_transient_error_does_not_disable(self):
        class APIConnectionError(Exception):
            pass
        n = {"i": 0}

        def flaky(kw):
            n["i"] += 1
            if n["i"] == 1:
                raise APIConnectionError("net")
            return reply(GOOD)
        s = step(ScriptedClient(flaky))
        self.assertIs(s.improve("q1?", None, REFUSAL), REFUSAL)
        self.assertEqual(s.improve("q2?", None, REFUSAL).text, GOOD["answer"])

    def test_max_calls_cap(self):
        c = ScriptedClient(lambda kw: reply(GOOD))
        s = step(c, max_calls=1)
        s.improve("q1?", None, REFUSAL)
        self.assertIs(s.improve("q2?", None, REFUSAL), REFUSAL)
        self.assertEqual(c.calls, 1)
        self.assertEqual(s.stats["skipped"], {"max_calls": 1})

    def test_unknown_word_skips_call(self):
        c = ScriptedClient(lambda kw: reply(GOOD))
        s = L.LLMStep(L.Config(enable=True), client=c,
                      retriever=lambda q, a: (list(PASSAGES), dict(INFO, unknown_words=["swift"])))
        self.assertIs(s.improve("SWIFT code?", None, REFUSAL), REFUSAL)
        self.assertEqual(c.calls, 0)

    def test_missing_package_behaves_like_rules(self):
        import importlib.util
        if importlib.util.find_spec("anthropic") is not None:
            self.skipTest("anthropic is installed; this test must not build a real client")
        s = L.LLMStep(L.Config(enable=True), retriever=lambda q, a: (list(PASSAGES), dict(INFO)))
        self.assertIs(s.improve("q?", None, REFUSAL), REFUSAL)
        self.assertIn("ModuleNotFoundError", s.stats["disabled"])
        self.assertEqual(s.stats["calls"], 0)

    def test_fake_client_round_trip(self):
        s = step(L.FakeClient())
        out = s.improve("What is the 12-month certificate APY?", None, REFUSAL)
        self.assertTrue(out.text.startswith("Regular Certificates"))
        self.assertEqual(s.stats["accepted"], 1)


class HybridCache(unittest.TestCase):
    def test_cache_and_disabled_identity(self):
        import importlib
        import os
        sys.modules.setdefault("rules", SimpleNamespace(RulesQA=lambda: None))   # no snapshots needed here
        sol = importlib.import_module("solution")
        rules_calls = []

        class StubRules:
            def answer(self, q, as_of=None):
                rules_calls.append(q)
                return REFUSAL
        old = os.environ.get("LLM_ENABLE")
        try:
            os.environ["LLM_ENABLE"] = "0"
            h = sol.Hybrid.__new__(sol.Hybrid)
            h.rules, h.llm, h.cache = StubRules(), None, {}
            self.assertIs(h.answer("q?"), REFUSAL)          # disabled: the rules object, untouched
            c = ScriptedClient(lambda kw: reply(GOOD))
            h.llm = step(c)
            a1 = h.answer("What is the 12-month APY?", "2026-09-28")
            a2 = h.answer("what is the 12 month APY", "2026-09-28")   # same normalised key
            self.assertIs(a1, a2)
            self.assertEqual(c.calls, 1)
            h.answer("What is the 12-month APY?", "2026-06-01")         # other as_of: new call
            self.assertEqual(c.calls, 2)
        finally:
            if old is None:
                os.environ.pop("LLM_ENABLE", None)
            else:
                os.environ["LLM_ENABLE"] = old


if __name__ == "__main__":
    unittest.main()

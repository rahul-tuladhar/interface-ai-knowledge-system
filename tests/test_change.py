"""Offline tests of the change route.

A change-framed question is the value question it contains; a question about the previous
reading is answered from the newest earlier crawl whose figures differ from the current ones.
Inverted pages, no kit data.
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import rules as R  # noqa: E402


def page(url, title, markdown):
    return SimpleNamespace(url=url, title=title, markdown=markdown, fetched_at="")


def snapshot(sid, taken, cert):
    return R.Snapshot(snapshot_id=sid, taken_on=taken, pages=[
        page("https://example.org/rates", "Certificate Rates",
             "# Certificate Rates\n\n| Loan Program | Term | Annual Percentage Yield (APY) |\n"
             "|---|---|---|\n| Share Certificate | 12 Months | %s APY |\n| Share Certificate | 24 Months | 3.10%% APY |\n" % cert),
    ])


def system():
    ks = R.RulesQA()
    ks.ingest(snapshot("01_2026-05-12_baseline", "2026-05-12", "3.50%"))
    ks.ingest(snapshot("02_2026-09-28_latest", "2026-09-28", "3.80%"))
    return ks


class ChangeRewriting(unittest.TestCase):
    def test_change_framing_is_stripped_to_the_value_question(self):
        variants, wants_prev = R.RulesQA()._change_variants(
            "Did the hardship grant amount change during 2026?")
        self.assertEqual(variants[0], "the hardship grant amount")
        self.assertIn("how much is the hardship grant", variants)
        self.assertFalse(wants_prev)

    def test_previous_value_questions_are_marked(self):
        variants, wants_prev = R.RulesQA()._change_variants(
            "What was the hardship grant amount before it changed?")
        self.assertTrue(wants_prev)
        self.assertTrue(variants)

    def test_version_comparison_clause_is_dropped(self):
        variants, _ = R.RulesQA()._change_variants(
            "What changed about auto loan rates between the May and September versions of the site?")
        self.assertNotIn("versions", variants[0])
        self.assertNotIn("between", variants[0])


class ChangeAnswers(unittest.TestCase):
    def test_change_framed_rate_question_answers_the_current_rate(self):
        out = system().answer("Did the 12 month certificate rate change?")
        self.assertTrue(out.confident)
        self.assertIn("3.80", out.text)
        self.assertNotIn("3.50", out.text)

    def test_previous_reading_comes_from_the_crawl_before_the_change(self):
        out = system().answer("What was the 12 month certificate rate before it changed?")
        self.assertTrue(out.confident)
        self.assertIn("3.50", out.text)
        self.assertNotIn("3.80", out.text)

    def test_question_without_change_framing_is_answered_as_before(self):
        plain = system().answer("What is the 12 month certificate rate?")
        framed = system().answer("Did the 12 month certificate rate change?")
        self.assertEqual(R.values_in(plain.text), R.values_in(framed.text))


if __name__ == "__main__":
    unittest.main()

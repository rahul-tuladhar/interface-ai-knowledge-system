"""Hybrid: the rules system (rules.py = lab candidate merge2, unchanged) plus an optional LLM step (llm_step.py).

build() returns an object with the kit's three methods. ingest() and conflicts() are the rules system's.
answer() asks the rules system first; only when LLM_ENABLE=1 and the rules answer is unconfident or a
refusal does it try the LLM step, which falls back to the rules answer on any doubt (guards, timeout, error,
call cap). Without LLM_ENABLE=1 the rules answer object is returned as is, so scores equal merge2's.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import llm_step  # noqa: E402
from rules import RulesQA  # noqa: E402


class Hybrid:
    def __init__(self):
        self.rules = RulesQA()
        self.cfg = llm_step.Config.from_env()
        self.llm = None
        if self.cfg.enable:
            self.llm = llm_step.LLMStep(self.cfg, retriever=lambda q, a: llm_step.retrieve(self.rules, q, a, self.cfg))
        self.cache: dict = {}

    def ingest(self, snapshot) -> None:
        self.rules.ingest(snapshot)
        self.cache.clear()

    def conflicts(self):
        return self.rules.conflicts()

    def answer(self, question: str, as_of: Optional[str] = None):
        ans = self.rules.answer(question, as_of)
        if self.llm is None:
            return ans
        key = (re.sub(r"\W+", " ", (question or "").lower()).strip(), (as_of or "")[:10])
        if key in self.cache:
            return self.cache[key]
        try:
            out = self.llm.improve(question or "", as_of, ans)
        except Exception:  # never let the optional step break an answer
            out = ans
        self.cache[key] = out
        return out


def build():
    return Hybrid()

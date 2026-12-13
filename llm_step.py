"""Optional LLM step on top of the rules system (rules.py, a copy of lab candidate merge2).

The rules answer first. Only when that answer is a refusal or unconfident (and, behind LLM_VERIFY=1, also
when it is confident) do we ask a small Claude model to answer from a handful of passages that the rules
system's own indexes return for the crawl that was valid at as_of. The model must return strict JSON; its
answer is accepted only if every guard passes, otherwise the rules answer stands.

Nothing here runs unless LLM_ENABLE=1. With LLM_ENABLE unset (or the `anthropic` package missing, or no
credentials) the hybrid returns the rules answer object unchanged, so it scores exactly like merge2.

Environment (all optional):
  LLM_ENABLE=1           turn the LLM step on (default off)
  LLM_MODEL              model id (default claude-haiku-5-5)
  LLM_TIMEOUT_S          hard deadline per call, seconds (default 1.5); on timeout the rules answer stands
  LLM_MAX_CALLS          calls per process before the step switches itself off (default 300)
  LLM_VERIFY=1           also send confident rules answers for a second opinion (default off)
  LLM_EFFORT             output_config.effort (default low)
  LLM_THINKING           disabled | adaptive | omit (default disabled; use adaptive for models that reject it)
  LLM_STRUCTURED=0       ask for JSON in the prompt only, without output_config.format (default 1)
  LLM_TOPK_PROSE/ROWS/FEES  passages per kind (default 8 / 8 / 4)
  LLM_STATS_FILE         write call/token counters here as JSON (compare.py sets it)
  LLM_LOG_FILE           append one JSON line per LLM call here (question, decision, guard verdict)
  LLM_FAKE=1             use the offline stub client (answers from the top passage; no network, no key)
  LLM_FAKE_LATENCY_S     stub latency in seconds (default 0)
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable, Optional

try:
    from contract import Answer, Source
except ImportError:  # unit tests without the harness on sys.path: same fields, the harness accepts either
    @dataclass
    class Source:  # type: ignore[no-redef]
        url: str
        snapshot_id: Optional[str] = None
        quote: Optional[str] = None

    @dataclass
    class Answer:  # type: ignore[no-redef]
        text: str
        sources: list = field(default_factory=list)
        confident: bool = True
        conflict_note: Optional[str] = None


PROMPT_VERSION = "v1"
# same as the kit's scorer (harness/scoring.py), copied so this module does not import the harness
NUM_RE = re.compile(r"(\$)?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(%|percent)?", re.I)
REFUSAL_RE = re.compile(
    r"\b(i (?:do not|don't|can't|cannot) (?:know|find|confirm)|not (?:sure|able to confirm)|"
    r"no (?:longer )?(?:available|offered)|isn't listed|is not listed|please (?:contact|call|visit)|"
    r"no information)\b",
    re.I,
)


def _env(name: str, default: str) -> str:
    v = os.environ.get(name)
    return default if v is None or v == "" else v


@dataclass
class Config:
    enable: bool = False
    fake: bool = False
    model: str = "claude-haiku-5-5"
    timeout_s: float = 1.5
    max_calls: int = 300
    verify: bool = False
    effort: str = "low"
    thinking: str = "disabled"
    structured: bool = True
    max_tokens: int = 400
    topk_prose: int = 8
    topk_rows: int = 8
    topk_fees: int = 4
    passage_chars: int = 400
    stats_file: Optional[str] = None
    log_file: Optional[str] = None
    fake_latency_s: float = 0.0

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            enable=_env("LLM_ENABLE", "0") == "1",
            fake=_env("LLM_FAKE", "0") == "1",
            model=_env("LLM_MODEL", "claude-haiku-5-5"),
            timeout_s=float(_env("LLM_TIMEOUT_S", "1.5")),
            max_calls=int(_env("LLM_MAX_CALLS", "300")),
            verify=_env("LLM_VERIFY", "0") == "1",
            effort=_env("LLM_EFFORT", "low"),
            thinking=_env("LLM_THINKING", "disabled"),
            structured=_env("LLM_STRUCTURED", "1") == "1",
            topk_prose=int(_env("LLM_TOPK_PROSE", "8")),
            topk_rows=int(_env("LLM_TOPK_ROWS", "8")),
            topk_fees=int(_env("LLM_TOPK_FEES", "4")),
            stats_file=os.environ.get("LLM_STATS_FILE") or None,
            log_file=os.environ.get("LLM_LOG_FILE") or None,
            fake_latency_s=float(_env("LLM_FAKE_LATENCY_S", "0")),
        )


@dataclass
class Passage:
    pid: str
    kind: str          # prose | row | fee
    text: str
    url: str
    sid: str           # snapshot id of the crawl it was read from
    date: str          # article date or table effective date; "" when the page carries none


# ----------------------------------------------------------------------------- retrieval
def retrieve(rq, question: str, as_of: Optional[str], cfg: Config) -> tuple[list[Passage], dict]:
    """Top passages for a question from the rules system's own indexes, restricted to the crawl the rules
    system treats as valid at as_of (RulesQA._live) and to tables / articles in force by then."""
    import rules as R   # the copied rules module (solution.py puts this folder on sys.path)

    qdate, stripped = R.question_date(question)
    if qdate and not as_of:
        as_of = qdate                          # "what was the rate in June 2026": the question dates itself
    if qdate and as_of and qdate[:7] == as_of[:7]:
        question = stripped
    si = rq._live(as_of)
    if si is None:
        return [], {}
    sd = rq.snaps[si]
    cap = as_of[:10] if as_of else None
    q = rq._correct(sd, question)
    info = {"sid": sd.sid, "taken": sd.taken, "as_of": cap or sd.taken}
    # a content word the site never uses (an unknown branch town, an identifier like SWIFT) cannot be
    # answered from the site: the rules refusal stands and no call is made
    info["unknown_words"] = sorted({w.lower() for w in re.findall(r"[A-Za-z]+", q)
                                    if len(w) >= 5 and w.lower() not in R.STOP and not sd.wdf.get(w.lower())
                                    and R.stem(w.lower()) not in sd.sdf})
    seen: set = set()

    def add(out, kind, text, url, date):
        text = re.sub(r"\s+", " ", text or "").strip()
        k = text.lower()
        if not text or k in seen:
            return
        seen.add(k)
        if len(text) > cfg.passage_chars:
            text = text[:cfg.passage_chars].rsplit(" ", 1)[0] + " ..."
        out.append(Passage("", kind, text, url, sd.sid, date or ""))

    qa = rq._parse_question(q)
    rate_q = bool(qa.get("rate_intent") or qa.get("attr"))
    fee_q = bool(re.search(r"\b(fees?|charges?|cost|costs|price|how much)\b", q, re.I))
    rows_out: list = []
    fees_out: list = []
    prose_out: list = []

    # table rows: question tokens against row label + table label/parent/title, idf-weighted, with rows of a
    # variant the question does not name (business, jumbo, IRA, special...) down-weighted; then the rules
    # system's own stale-copy resolution, so a superseded row never reaches the model
    rt = set(R.toks(q)) - R.STOP - R.STOP_STEMS
    scored = []
    for r in sd.rows:
        T = r.table
        if cap and T.eff and T.eff > cap:
            continue                            # not yet in force on as_of
        bag = set(r.toks) | T.ltoks | (T.ttoks or set())
        s = sum(sd.row_idf.get(t, 0.0) for t in rt & bag)
        if s > 0:
            s *= 0.4 ** len((T.ltoks & R.NONDEFAULT) - rt)
            scored.append((s, T.auth, r))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    rank = {id(r): i for i, (_, _, r) in enumerate(scored[:60])}
    old_cap = rq.cap
    rq.cap = cap
    try:
        keep, _ = rq._resolve(sd, [r for _, _, r in scored[:60]])
    finally:
        rq.cap = old_cap
    keep.sort(key=lambda r: rank.get(id(r), 1 << 30))
    for r in keep[:cfg.topk_rows if rate_q else max(1, cfg.topk_rows // 3)]:
        T = r.table
        head = " / ".join(x for x in (T.parent, T.label) if x) or T.title
        vals = ", ".join("%s %s" % (v, R.ATTR_NAME.get(a, a)) for a, v in r.vals.items())
        add(rows_out, "row", "%s | %s: %s%s" % (head, r.label or "(row)", vals,
                                               " (effective %s)" % T.eff if T.eff else ""), T.url, T.eff or "")

    # fee / "label $value" records
    ft = set(R.ftoks(q))
    fees = []
    for f in sd.fees:
        s = 2 * len(ft & f["lt"]) + len(ft & f["st"])
        if (ft & f["lt"]) and s >= (2 if fee_q else 4):
            fees.append((s, f["auth"], f))
    fees.sort(key=lambda x: (-x[0], -x[1]))
    for _, _, f in fees[:cfg.topk_fees]:
        add(fees_out, "fee", "%s | %s%s: %s" % (f["title"], (f["sect"] + " | ") if f["sect"] else "", f["label"], f["value"]),
            f["url"], "")

    # prose units: BM25 over the rules system's unit index; articles dated after as_of are excluded
    qt = [t for t in dict.fromkeys(R.ptoks(q)) if t not in R.PSTOP]
    k1, b = 1.2, 0.75
    acc: dict = defaultdict(float)
    for t in qt:
        idf = sd.idf.get(t)
        if not idf:
            continue
        for idx, c in sd.post.get(t, ()):
            u = sd.units[idx]
            acc[idx] += idf * c * (k1 + 1) / (c + k1 * (1 - b + b * u.dl / sd.avgdl))
    ranked = sorted(acc.items(), key=lambda kv: (-kv[1], -sd.units[kv[0]].auth, kv[0]))
    n = 0
    for idx, _ in ranked:
        u = sd.units[idx]
        if cap and u.date and u.date > cap:
            continue
        before = len(prose_out)
        dated = u.cls in ("newsroom", "blog") or (u.date and u.date != sd.taken)
        add(prose_out, "prose", u.text, u.url, u.date if dated else "")
        n += len(prose_out) > before
        if n >= cfg.topk_prose:
            break

    # the passages most likely to hold the answer come first
    if rate_q:
        out = rows_out + fees_out + prose_out
    elif fee_q:
        out = fees_out + prose_out + rows_out
    else:
        out = prose_out + fees_out + rows_out
    for i, p in enumerate(out, 1):
        p.pid = "P%d" % i
    return out, info


# ----------------------------------------------------------------------------- prompt
SYSTEM = """You answer a credit union member's question using only numbered passages taken from the credit union's website as it stood on a given date. A rules engine has already drafted an answer; you see it too.

Decide one of:
- "keep_draft": the draft already answers the question correctly from the passages.
- "answer": the passages state the answer for exactly what was asked, and the draft is a refusal, says it is unsure, or gives the wrong figure or the wrong product.
- "refuse": the passages do not state it. A different product, term, tier, branch, year or attribute (rate vs APY vs APR, 12-month vs 6-month, business vs personal, intro vs standard) is not the answer. Do not guess and do not use outside knowledge.

When you answer:
- Give only the value(s) for what was asked, as the passages state them on that date. No other tiers, no older values, no ranges you were not asked for.
- Every number in "answer" must appear in the passages you cite.
- "answer" is one or two short sentences a member can read.
- "passage_ids" lists the ids of the passages you used, e.g. ["P3"].
- "quote" copies one short span (under 200 characters) verbatim from a cited passage that supports the answer.
- "confident" is true only when the cited passages state the answer directly.
For "keep_draft" and "refuse", set "answer" and "quote" to "" and "passage_ids" to [].

Reply with one JSON object only: {"decision": ..., "answer": ..., "confident": ..., "passage_ids": [...], "quote": ...}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["answer", "keep_draft", "refuse"]},
        "answer": {"type": "string"},
        "confident": {"type": "boolean"},
        "passage_ids": {"type": "array", "items": {"type": "string"}},
        "quote": {"type": "string"},
    },
    "required": ["decision", "answer", "confident", "passage_ids", "quote"],
    "additionalProperties": False,
}


def build_user_message(question: str, info: dict, draft, passages: list[Passage]) -> str:
    lines = ["Question: %s" % question.strip(),
             "Answer as the website stood on %s (crawl %s)." % (info.get("as_of"), info.get("sid")),
             "Draft answer (%s): %s" % ("confident" if draft.confident else "unconfident",
                                         re.sub(r"\s+", " ", draft.text or "")[:400]),
             "", "Passages:"]
    for p in passages:
        lines.append("[%s] %s | %s | %s" % (p.pid, p.kind, p.url, ("dated " + p.date) if p.date else "undated"))
        lines.append(p.text)
    return "\n".join(lines)


def build_request(cfg: Config, user: str) -> dict:
    kw = {"model": cfg.model, "max_tokens": cfg.max_tokens, "system": SYSTEM,
          "messages": [{"role": "user", "content": user}]}
    # No temperature: Claude Haiku 5.5 and API version 2026-10-21 reject non-default sampling parameters.
    # Determinism comes from thinking off, low effort, a fixed schema and the answer cache.
    oc = {}
    if cfg.effort:
        oc["effort"] = cfg.effort
    if cfg.structured:
        oc["format"] = {"type": "json_schema", "schema": SCHEMA}
    if oc:
        kw["output_config"] = oc
    if cfg.thinking in ("disabled", "adaptive"):
        kw["thinking"] = {"type": cfg.thinking}
    return kw


# ----------------------------------------------------------------------------- parsing and guards
def parse_response(resp) -> Optional[dict]:
    """The model's JSON, validated; None when the reply is unusable."""
    if resp is None or getattr(resp, "stop_reason", None) in ("refusal", "max_tokens"):
        return None
    text = "".join(getattr(b, "text", "") or "" for b in (getattr(resp, "content", None) or [])
                   if getattr(b, "type", None) == "text")
    return parse_json(text)


def parse_json(text: str) -> Optional[dict]:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        d = json.loads(t)
    except ValueError:
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except ValueError:
            return None
    if not isinstance(d, dict) or d.get("decision") not in ("answer", "keep_draft", "refuse"):
        return None
    ans, quote, conf, ids = d.get("answer", ""), d.get("quote", ""), d.get("confident", False), d.get("passage_ids", [])
    if not isinstance(ans, str) or not isinstance(quote, str) or not isinstance(conf, bool) or \
            not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
        return None
    return {"decision": d["decision"], "answer": ans.strip(), "confident": conf,
            "passage_ids": [x.strip() for x in ids], "quote": quote.strip()}


def numbers(text: str) -> set:
    out = set()
    for m in NUM_RE.finditer(text or ""):
        unit = "$" if m.group(1) else ("%" if m.group(4) else "")
        out.add((unit, round(float(m.group(2).replace(",", "") + ("." + m.group(3) if m.group(3) else "")), 4)))
    return out


def _qnorm(s: str) -> str:
    s = (s or "").lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace("**", "").replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip()


def check_guards(parsed: dict, passages: list[Passage], sid: str, cap: Optional[str], question: str) -> tuple[bool, str]:
    """Accept an LLM answer only if (1) it cites passages we sent, all from the as_of-valid crawl and in force
    by as_of, (2) its quote is verbatim in a cited passage, (3) every number in it is in a cited passage
    (or in the question)."""
    if not parsed.get("answer"):
        return False, "empty_answer"
    by_id = {p.pid: p for p in passages}
    ids = list(dict.fromkeys(parsed.get("passage_ids") or []))
    if not ids:
        return False, "no_citation"
    if any(i not in by_id for i in ids):
        return False, "unknown_passage_id"
    cited = [by_id[i] for i in ids]
    for p in cited:
        if p.sid != sid:
            return False, "wrong_snapshot"
        if cap and p.date and p.date[:10] > cap:
            return False, "after_as_of"
    q = _qnorm(parsed.get("quote", "")).strip(" .,;:\"'")
    if len(q) < 6:
        return False, "no_quote"
    parts = [x.strip(" .,;:\"'") for x in re.split(r"\s*(?:\.\.\.|…)\s*", q) if x.strip(" .,;:\"'")]
    texts = [_qnorm(p.text) for p in cited]
    if not parts or not any(all(x in t for x in parts) for t in texts):
        return False, "quote_not_found"
    allowed = {v for p in cited for _, v in numbers(p.text)} | {v for _, v in numbers(question)}
    for _, v in sorted(numbers(parsed["answer"])):
        if v not in allowed:
            return False, "number_not_in_passages"
    return True, "ok"


# ----------------------------------------------------------------------------- offline stub client
class FakeClient:
    """Stands in for anthropic.Anthropic() offline: answers with the first sentence of passage P1."""

    def __init__(self, latency_s: float = 0.0):
        self.latency_s = latency_s
        self.calls = 0
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls += 1
        if self.latency_s:
            time.sleep(self.latency_s)
        user = kw["messages"][0]["content"]
        m = re.search(r"^\[P1\][^\n]*\n([^\n]*)", user, re.M)
        if not m:
            body = {"decision": "refuse", "answer": "", "confident": False, "passage_ids": [], "quote": ""}
        else:
            text = m.group(1)
            first = re.split(r"(?<=[.!?])\s+", text)[0]
            body = {"decision": "answer", "answer": first, "confident": True, "passage_ids": ["P1"],
                    "quote": text[:80].rsplit(" ", 1)[0] if len(text) > 80 else text}
        out = json.dumps(body)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=out)], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=(len(kw.get("system", "")) + len(user)) // 4,
                                                     output_tokens=len(out) // 4))


def make_client(cfg: Config):
    """The real SDK client, or the stub. Raises when the package or credentials are missing."""
    if cfg.fake:
        return FakeClient(cfg.fake_latency_s)
    import anthropic  # noqa: WPS433 - optional dependency
    # Zero-arg credential resolution: ANTHROPIC_API_KEY, or a profile from `ant auth login`.
    # max_retries=0: a retry cannot fit in the per-answer budget; the rules answer is the fallback.
    return anthropic.Anthropic(timeout=cfg.timeout_s, max_retries=0)


# errors that will repeat on every call (bad key, bad model id, bad parameter): switch the step off
FATAL_ERRORS = {"AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError",
                "UnprocessableEntityError"}


# ----------------------------------------------------------------------------- the step
class LLMStep:
    def __init__(self, cfg: Config, retriever: Callable, client=None):
        self.cfg = cfg
        self.retriever = retriever
        self._client = client
        self.disabled: Optional[str] = None
        self.lock = threading.Lock()
        self.pool = cf.ThreadPoolExecutor(max_workers=4, thread_name_prefix="llm")
        self.stats = {"model": cfg.model, "fake": cfg.fake, "prompt_version": PROMPT_VERSION,
                      "questions_seen": 0, "triggered": 0, "calls": 0, "input_tokens": 0, "output_tokens": 0,
                      "accepted": 0, "kept_draft": 0, "refused": 0, "timeouts": 0, "errors": 0, "parse_fail": 0,
                      "guard_fail": {}, "skipped": {}, "late_responses": 0, "disabled": None,
                      "call_latency_s": []}

    # -- bookkeeping
    def _bump(self, key: str, sub: Optional[str] = None, n: int = 1):
        with self.lock:
            if sub is None:
                self.stats[key] += n
            else:
                self.stats[key][sub] = self.stats[key].get(sub, 0) + n

    def _flush(self):
        if not self.cfg.stats_file:
            return
        with self.lock:
            data = json.dumps(self.stats, indent=1)
        tmp = self.cfg.stats_file + ".tmp"
        try:
            with open(tmp, "w") as f:
                f.write(data)
            os.replace(tmp, self.cfg.stats_file)
        except OSError:
            pass

    def _log(self, rec: dict):
        if not self.cfg.log_file:
            return
        with self.lock:
            try:
                with open(self.cfg.log_file, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            except OSError:
                pass

    def _disable(self, why: str):
        self.disabled = why
        with self.lock:
            self.stats["disabled"] = why

    def client(self):
        if self._client is None and not self.disabled:
            try:
                self._client = make_client(self.cfg)
            except Exception as e:  # package missing or no credentials: behave like the rules system
                self._disable("client: %s" % type(e).__name__)
        return self._client

    # -- policy
    def trigger(self, ans) -> Optional[str]:
        if not ans.confident:
            return "unconfident"
        if REFUSAL_RE.search(ans.text or ""):
            return "refusal"
        if self.cfg.verify:
            return "verify"
        return None

    def _call(self, kw: dict, started: float, deadline_hit: dict):
        resp = self._client.messages.create(**kw)
        usage = getattr(resp, "usage", None)
        with self.lock:
            self.stats["input_tokens"] += int(getattr(usage, "input_tokens", 0) or 0)
            self.stats["output_tokens"] += int(getattr(usage, "output_tokens", 0) or 0)
            self.stats["call_latency_s"].append(round(time.time() - started, 3))
            if deadline_hit.get("hit"):
                self.stats["late_responses"] += 1
        if deadline_hit.get("hit"):
            self._flush()
        return resp

    # -- main entry
    def improve(self, question: str, as_of: Optional[str], rules_ans):
        self._bump("questions_seen")
        why = self.trigger(rules_ans)
        if why is None:
            return rules_ans
        self._bump("triggered")
        try:
            return self._improve(question, as_of, rules_ans, why)
        finally:
            self._flush()

    def _improve(self, question, as_of, rules_ans, why):
        if self.disabled:
            self._bump("skipped", "disabled")
            return rules_ans
        if self.stats["calls"] >= self.cfg.max_calls:
            self._bump("skipped", "max_calls")
            return rules_ans
        passages, info = self.retriever(question, as_of)
        if info.get("unknown_words"):
            self._bump("skipped", "unknown_word")
            return rules_ans
        if not passages:
            self._bump("skipped", "no_passages")
            return rules_ans
        if self.client() is None:
            self._bump("skipped", "disabled")
            return rules_ans
        user = build_user_message(question, info, rules_ans, passages)
        kw = build_request(self.cfg, user)
        self._bump("calls")
        t0 = time.time()
        flag = {"hit": False}
        rec = {"question": question, "as_of": as_of, "trigger": why, "sid": info.get("sid"),
               "n_passages": len(passages), "prompt_chars": len(SYSTEM) + len(user),
               "rules_text": (rules_ans.text or "")[:300]}
        try:
            resp = self.pool.submit(self._call, kw, t0, flag).result(timeout=self.cfg.timeout_s)
        except cf.TimeoutError:
            flag["hit"] = True
            self._bump("timeouts")
            self._log(dict(rec, outcome="timeout", latency_s=round(time.time() - t0, 3)))
            return rules_ans
        except Exception as e:
            name = type(e).__name__
            self._bump("errors")
            if name in FATAL_ERRORS:
                self._disable("%s: %s" % (name, str(e)[:200]))
            self._log(dict(rec, outcome="error", error=name, latency_s=round(time.time() - t0, 3)))
            return rules_ans
        rec["latency_s"] = round(time.time() - t0, 3)
        parsed = parse_response(resp)
        if parsed is None:
            self._bump("parse_fail")
            self._log(dict(rec, outcome="parse_fail", stop_reason=getattr(resp, "stop_reason", None)))
            return rules_ans
        rec.update(decision=parsed["decision"], llm_answer=parsed["answer"], cited=parsed["passage_ids"],
                   quote=parsed["quote"], llm_confident=parsed["confident"])
        if parsed["decision"] == "keep_draft":
            self._bump("kept_draft")
            self._log(dict(rec, outcome="kept_draft"))
            return rules_ans
        if parsed["decision"] == "refuse":
            # the rules answer was already unconfident (or, in verify mode, is kept): a refusal changes nothing
            self._bump("refused")
            self._log(dict(rec, outcome="refused"))
            return rules_ans
        ok, reason = check_guards(parsed, passages, info.get("sid"), info.get("as_of"), question)
        if not ok:
            self._bump("guard_fail", reason)
            self._log(dict(rec, outcome="guard_fail", reason=reason))
            return rules_ans
        by_id = {p.pid: p for p in passages}
        parts = [x for x in re.split(r"\s*(?:\.\.\.|…)\s*", _qnorm(parsed["quote"]).strip(" .,;:\"'")) if x]
        srcs = []
        for pid in dict.fromkeys(parsed["passage_ids"]):
            p = by_id[pid]
            quote = parsed["quote"] if parts and all(x in _qnorm(p.text) for x in parts) else p.text[:200]
            if all(s.url != p.url for s in srcs):
                srcs.append(Source(url=p.url, snapshot_id=p.sid, quote=quote))
        self._bump("accepted")
        self._log(dict(rec, outcome="accepted"))
        return Answer(text=parsed["answer"], sources=srcs, confident=bool(parsed["confident"]),
                      conflict_note=None)

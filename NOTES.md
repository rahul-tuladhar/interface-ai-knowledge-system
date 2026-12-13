# interface.ai knowledge system: dated fact store, answered by rules

A `solution.py` for the credit-union knowledge hackathon. It reads the five dated crawls
in order, resolves which copy of a fact is current, and answers from templates, so the
text it returns contains one resolved value and the page that carries it. It does not
call a model and does not use the network.

Submission shape: this folder, with `build()` in `solution.py` returning an object that
implements `ingest(snapshot)`, `answer(question, as_of=None)` and `conflicts()`. The
module imports the kit's `contract` types when the harness is importable and otherwise
falls back to identical dataclasses defined locally, so the folder also runs on its own.

## Files

| File | What it is |
|---|---|
| `solution.py` | `build()` returns the hybrid. `ingest()` and `conflicts()` are the rules system's; `answer()` asks the rules first and only then the optional LLM step. |
| `rules.py` | The rules system: parsing, dated facts, resolution, routes, templates, conflicts. Standard library only. |
| `llm_step.py` | Optional answer-time step: retrieval, prompt, client, JSON parsing, guards, deadline, call cap, counters. Off unless `LLM_ENABLE=1`. |
| `requirements.txt` | `anthropic>=2.0.0`, needed only for the optional step. The rules system needs nothing outside the standard library. |
| `tests/test_llm_step.py` | 30 offline unit tests of the optional step's guards, parsing, fallbacks, cache and cap. No network. |

## How it decides

**Ingest** parses every page of every snapshot into two things:

- table rows, as typed facts: product label path, row qualifiers (term, balance tier, loan
  amount, model-year band, purchase or refinance, IRA type), value columns, the
  block-level "Rates are effective as of" date, and the page class. Rows are grouped into
  table clusters: the same product table seen on several pages and in several crawls.
- prose units (sentences, sentence pairs, short lists) for a BM25 fallback.

**Resolution** for a question, at a cutoff date:

1. the newest snapshot with `taken_on` at or before the cutoff (the latest ingest when no
   date is given);
2. within a cluster, the newest effective date at or before the cutoff;
3. then page authority (rate sheet above product pages, which beat guidance, calculators
   and landing pages, which beat PDFs, newsroom and blog);
4. then first-seen novelty, so a block that appeared in a later crawl outranks an older
   unstamped copy;
5. then support counted after collapsing identical spans, so boilerplate repeated across
   hundreds of pages counts once.

**Change questions.** A question framed as a change ("did the hardship grant amount change
during 2026", "what changed about auto loan rates between the May and September versions") is
read as the value question inside it: the change verbs, the date clause and the version
comparison are removed, and a how-much phrasing is added for money attributes. A question
asking for the previous reading ("what was it before") is answered from the newest earlier
crawl whose figures differ from the current ones.

**Answering** routes the question to a fact (product words plus term, tier, model-year or
amount qualifier plus attribute), renders a fixed template from the surviving rows, and
cites the page that carries the winner. A named tier gets that tier; otherwise records
list every term, savings give the tier table, cards list all four, mortgages lead with the
named or standard loan-amount tier. Questions no fact covers go to a strict BM25 fallback
over deduplicated units of the crawl in force, or are refused with a digit-free template
and `confident=False`. Refusals carry no numbers at all, because the scorer zeroes a
refusal that adds one.

**conflicts()** emits one entry per fact key whose live copies disagree: distinct values,
a source per value, the winner as `resolution`, and the rule that picked it as `reason`.
Tiers, rate-versus-APY and personal-versus-business are different keys, so they are never
reported as contradictions.

## The optional LLM step

Off by default and not needed for any of the numbers below. With `LLM_ENABLE=1` and
credentials (`ant auth login` or `ANTHROPIC_API_KEY`) it may replace an unconfident or
refused rules answer with a model answer, after these guards: it must cite passages that
were sent, from the crawl in force, dated no later than the cutoff; the quote must be
verbatim in a cited passage; and every number in the answer must appear in a cited passage
or in the question. Any guard failure, timeout (1.5 s) or error keeps the rules answer.
Answers are cached per normalised question and date, and calls are capped.

It sends the question, the cutoff date, the rules draft and up to 20 short passages of the
credit union's pages to Anthropic's API, under the operator's key. Grading needs no key:
without `LLM_ENABLE=1` the hybrid returns the rules answer object untouched.

## What it scores

Run through the kit's own harness (`harness/run_eval.py`), conflict gold supplied where
the set has one:

| Set | Items | QA | Final |
|---|---:|---:|---:|
| Public practice questions | 40 | 0.9147 | 0.9147 |
| Internal dev set (the one tuned against) | 128 | 0.9486 | 0.9403 |
| Internal fresh set (not tuned against) | 88 | 0.7936 | 0.6406 |
| Sealed holdout written by a separate author | 68 | 0.7845 | 0.7801 |
| Change-focused set, before the change rewrite | 8 | 0.5000 | 0.5000 |
| Change-focused set, after the change rewrite | 8 | 0.8750 | 0.8750 |

Latency p95 is 0.02-0.04 s and ingest is about 34 s on this machine, well inside the
30-minute budget. Consistency is 0.98 on dev and 0.71 on the fresh set, where paraphrases
diverge. The dev number is the one the system was developed against; the last two rows are
the honest estimate.

## Known limits

- **Change questions are the thinnest route.** Questions that name the value and ask whether
  it moved are handled. Open-ended requests ("what changed between these site versions") still
  fall back to listing the current values, and the previous figure is printed only when the
  question asks for it.
- **Conflict recall depends on gold size.** It submits a fixed 25 entries. On the holdout
  gold its F1 is 0.73 at 0.94 recall; on sets where the gold is larger, precision drops.
- **Prose passages are not de-staled** the way table rows are, so a landing page still
  live in the newest crawl can carry an old figure into the BM25 fallback.
- **Vocabulary is for this site.** Brand tokens and synonyms are written for dupaco.com;
  a different credit union would need its own lexicon.
- **No snapshot data is in this repository.** The crawls were shared for the exercise and
  stay out of it, along with the eval questions.

## Reproducing

From the top of the kit, with this folder as the submission:

```bash
python harness/run_eval.py --submission /path/to/this/folder --eval eval/public_eval.jsonl
python3 -m unittest discover -s tests -v          # 30 offline tests, no network
```

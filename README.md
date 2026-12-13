# interface.ai knowledge hackathon

A knowledge system that answers credit-union member questions from five dated crawls of
one website, where pages contradict each other, old tables stay live, and a wrong or stale
number scores zero.

The approach: compile every page into a dated fact store, resolve which observation is
valid for the date being asked about, and answer from a template that carries the winning
value and the page that holds it. No model at answer time, no network, standard library
only.

See [NOTES.md](NOTES.md) for the design, the resolution order, the measured scores and the
known limits.

## Run it

From the top of the assignment kit, with this folder as the submission:

```bash
python harness/run_eval.py --submission /path/to/this/folder --eval eval/public_eval.jsonl
```

The folder implements the kit's contract: `build()` returns an object with `ingest()`,
`answer(question, as_of=None)` and `conflicts()`.

```bash
python3 -m unittest discover -s tests -v      # 30 offline tests
```

## Layout

```
solution.py     build(): rules system plus an optional LLM step, off by default
rules.py        the rules system: parsing, dated facts, resolution, routes, conflicts
llm_step.py     optional answer-time LLM step with guards and a deadline
tests/          offline unit tests for the optional step
NOTES.md        design, scores, limits
```

## What is not here

The crawls and the eval questions. The snapshot data was shared for the exercise only and
is not redistributed. Nothing in this repository needs it to run tests, and the scorer
supplies the snapshots at grading time.

## Optional LLM mode

`LLM_ENABLE=1` plus an `ANTHROPIC_API_KEY` (or `ant auth login`) lets a model revise
unconfident answers, guarded by citation and number checks. Grading needs no key; without
the flag the system is pure rules.

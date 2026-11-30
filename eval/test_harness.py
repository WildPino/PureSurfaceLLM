"""Offline checks for the answer parsers (no server, no datasets needed).

Run: python -I eval/test_harness.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as h  # noqa: E402


def check(name, got, want):
    status = "ok  " if got == want else "FAIL"
    print(f"{status} {name}: got {got!r}, want {want!r}")
    return got == want


cases = [
    ("mc plain", h.score_mc("blah\nAnswer: C", "C")[0], True),
    ("mc bold+paren", h.score_mc("**Answer:** (B)", "B")[0], True),
    ("mc boxed", h.score_mc(r"so \boxed{D}", "D")[0], True),
    ("mc boxed text", h.score_mc(r"\boxed{\text{E}}", "E")[0], True),
    ("mc last wins", h.score_mc("Answer: A ... wait. Answer: G", "G")[0], True),
    ("mc wrong", h.score_mc("Answer: A", "B")[0], False),
    ("mc missing", h.score_mc("I am not sure", "B")[0], False),
    ("int boxed", h.score_int(r"so \boxed{70}", "70")[0], True),
    ("int tail", h.score_int("the answer is 204.", "204")[0], True),
    ("int wrong", h.score_int(r"\boxed{71}", "70")[0], False),
]
gold = dict(prompt='def add(a, b):\n    """add"""\n', test="def check(f):\n    assert f(1, 2) == 3\n", entry="add")
cases += [
    ("code pass", h.score_code("```python\ndef add(a, b):\n    return a + b\n```", gold)[0], True),
    ("code fail", h.score_code("```python\ndef add(a, b):\n    return a - b\n```", gold)[0], False),
    ("code body only", h.score_code("```python\n    return a + b\n```", gold)[0], True),
]
ok = all(check(*c) for c in cases)
sys.exit(0 if ok else 1)

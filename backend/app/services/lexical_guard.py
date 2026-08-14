"""Lexical guard for semantic cache hits.

Embeddings are nearly blind to negation and quantity: "can I cancel same
day?" and "can I cancel without a fee same day?" embed close together but
mean different things, and serving the cached answer for the wrong one is
a confidently wrong policy statement. Before a semantic hit is served,
this guard requires the query and the cached question to agree on:

- negation (either both negate or neither does),
- the exact set of numbers mentioned ("24 hours" vs "48 hours"),
- policy-term *classes* -- money/fee words, refunds, penalties, insurance,
  etc. Classes rather than raw tokens so true paraphrases survive ("what
  does it cost" / "how much do you charge" are both class `money`), while
  a policy concept present on only one side blocks the hit.

Precision-first by design: a blocked true paraphrase costs one LLM call;
a wrongly served answer costs trust.
"""

from __future__ import annotations

import re

_NEGATION_WORDS = {
    "not", "no", "without", "never", "cant", "cannot", "wont", "dont",
    "doesnt", "isnt", "arent", "non", "except", "excluding",
}

# token -> policy class; compared as class sets
_POLICY_CLASSES: dict[str, str] = {}
for _cls, _terms in {
    "money": (
        "fee", "fees", "charge", "charges", "charged", "cost", "costs",
        "price", "prices", "pricing", "pay", "paid", "payment", "payments",
    ),
    "free": ("free",),
    "refund": ("refund", "refunds", "refunded", "refundable"),
    "penalty": ("penalty", "penalties", "fine", "fines"),
    "insurance": ("insurance", "insured"),
    "prescription": ("prescription", "prescriptions", "medicine", "medicines"),
    "discount": ("discount", "discounts", "coupon", "coupons"),
    "urgency": ("today", "tonight", "tomorrow", "weekend", "weekends", "emergency"),
}.items():
    for _term in _terms:
        _POLICY_CLASSES[_term] = _cls

_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}


def _tokens(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9']+", " ", text.lower()).replace("'", "").split()


def _numbers(tokens: list[str]) -> set[str]:
    found = set()
    for token in tokens:
        if token.isdigit():
            found.add(token)
        elif token in _NUMBER_WORDS:
            found.add(_NUMBER_WORDS[token])
    return found


def lexical_guard(query: str, cached_question: str) -> bool:
    """True when serving the cached answer is lexically safe."""
    q_tokens, c_tokens = _tokens(query), _tokens(cached_question)

    q_negated = any(t in _NEGATION_WORDS for t in q_tokens)
    c_negated = any(t in _NEGATION_WORDS for t in c_tokens)
    if q_negated != c_negated:
        return False

    if _numbers(q_tokens) != _numbers(c_tokens):
        return False

    q_classes = {_POLICY_CLASSES[t] for t in q_tokens if t in _POLICY_CLASSES}
    c_classes = {_POLICY_CLASSES[t] for t in c_tokens if t in _POLICY_CLASSES}
    return q_classes == c_classes

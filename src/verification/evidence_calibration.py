"""Calibrate evidence relation scores using lexical and numerical alignment."""

from difflib import SequenceMatcher
from itertools import pairwise
import math
import unicodedata

import regex

from src.retrieval.tokenizer import is_romanized_hindi, tokenize

LABELS = ("entailment", "neutral", "contradiction")
# Grammatical words are excluded from lexical alignment. Facts and names
# are never localization or topic-specific inputs to the classifier.
_FUNCTION_WORDS = set(
    "a an the is are was were has have had of at on in by for from to with and or did that as only "
    "का की के में पर ने को से ने है हैं था थीं थी थे का ही और या केवल सिर्फ "
    "ki ka ke mein hai hain tha thi the ne ko se aur sirf".split()
)
_TITLE_WORD = regex.compile(r"\b\p{Lu}[\p{Ll}\p{M}]+\b")
_DIGITS = regex.compile(r"(?<![\p{L}\p{N}])\d+(?:[.,]\d+)*(?![\p{L}\p{N}])")
_DEVANAGARI = regex.compile(r"\p{Devanagari}")


def _overlap(a, b):
    intersection = len(a & b)
    return (intersection / max(1, len(a)), intersection / max(1, len(b)))


def features(claim, evidence, scores):
    """Represent wording overlap and differences without storing vocabulary."""
    claim, evidence = (unicodedata.normalize("NFKC", text) for text in (claim, evidence))
    c, e = (tokenize(text) for text in (claim, evidence))
    c_words, e_words = (
        [w for w in words if w not in _FUNCTION_WORDS and not w.isdecimal()]
        for words in (c, e)
    )
    c_names, e_names = (
        {word.casefold() for word in _TITLE_WORD.findall(text)} - _FUNCTION_WORDS
        for text in (claim, evidence)
    )
    c_digits, e_digits = (
        {
            "".join(str(unicodedata.decimal(ch)) if ch.isdecimal() else ch for ch in value)
            for value in _DIGITS.findall(text)
        }
        for text in (claim, evidence)
    )
    word_overlap = _overlap(set(c_words), set(e_words))
    pair_overlap = _overlap(set(pairwise(c_words)), set(pairwise(e_words)))
    name_overlap = _overlap(c_names, e_names)
    digit_overlap = _overlap(c_digits, e_digits)
    span = SequenceMatcher(None, c_words, e_words, autojunk=False).find_longest_match()
    claim_hindi, evidence_hindi = (_DEVANAGARI.search(text) is not None for text in (claim, evidence))
    romanized = is_romanized_hindi(claim)
    return [
        *(math.log(max(scores[label], 1e-8)) for label in LABELS),
        *word_overlap,
        *pair_overlap,
        *name_overlap,
        bool(c_names and e_names and not c_names & e_names),
        bool(c_names - e_names and e_names - c_names),
        bool(c_digits and e_digits),
        *digit_overlap,
        bool(c_digits and e_digits and not c_digits & e_digits),
        span.size / max(1, min(len(c_words), len(e_words))),
        *_overlap(set(c_words[:3]), set(e_words[:3])),
        bool(c_words and e_words and c_words[0] == e_words[0]),
        claim_hindi,
        evidence_hindi,
        romanized,
        pair_overlap[0] * (1 - name_overlap[0]) if c_names and e_names else 0,
        word_overlap[0] * digit_overlap[0],
        word_overlap[0] if c_digits and e_digits and not c_digits & e_digits else 0,
        word_overlap[0] if claim_hindi == evidence_hindi else 0,
    ]


def calibrated_scores(claim, evidence, scores, weights, intercept):
    """Add the learned correction in log space and return normalized scores."""
    feature_values = features(claim, evidence, scores)
    logits = [
        math.log(max(scores[label], 1e-8))
        + offset + sum(weight * value for weight, value in zip(row, feature_values))
        for label, row, offset in zip(LABELS, weights, intercept)
    ]
    highest = max(logits)
    exponentials = [math.exp(logit - highest) for logit in logits]
    denominator = sum(exponentials)
    return {label: value / denominator for label, value in zip(LABELS, exponentials)}

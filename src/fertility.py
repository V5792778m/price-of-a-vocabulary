"""Fertility measurement for Phase One of the capstone.

Every public function here returns plain Python or pandas objects and states
its units, because this project reports three quantities that are easy to
confuse: tokens per word (the tokeniser's granularity), the token-count ratio
against English (the billing premium), and bytes per token.

Definitions used throughout:

fertility
    tokens / whitespace-delimited words, for one language and one tokeniser.
    A property of the tokeniser applied to that language, not of any model.

token ratio (the premium)
    tokens(target sentence) / tokens(English sentence of identical content).
    This is the quantity a user pays for, because FLORES sentences are
    translations of one another and so carry the same meaning.

bytes per token
    UTF-8 bytes / tokens. Higher means each token carries more text.

Fertility and the token ratio are not the same thing and need not move
together: Kiswahili is agglutinative, so it expresses a sentence in fewer
words than English, which can mask a high tokens-per-word figure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def read_flores(path: str) -> list[str]:
    """Read one FLORES-200 split file and return its sentences, in order.

    The files are one sentence per line, UTF-8, and the nth line of every
    language file is a translation of the nth line of every other, which is
    what makes the comparisons here paired.
    """
    with open(path, encoding="utf-8") as fh:
        return [line.rstrip("\n") for line in fh if line.strip()]


@dataclass
class Counts:
    """Per-sentence counts for one language under one tokeniser.

    Attributes are numpy arrays of equal length, aligned by sentence index:
    tokens (count), words (whitespace-delimited count), nbytes (UTF-8 bytes).
    """

    tokens: np.ndarray
    words: np.ndarray
    nbytes: np.ndarray

    def fertility(self) -> float:
        """Tokens per word, pooled over all sentences."""
        return float(self.tokens.sum() / self.words.sum())

    def bytes_per_token(self) -> float:
        """UTF-8 bytes per token, pooled over all sentences."""
        return float(self.nbytes.sum() / self.tokens.sum())


def count_sentences(encode, sentences: list[str]) -> Counts:
    """Tokenise every sentence and return aligned per-sentence counts.

    `encode` is any callable taking a string and returning a list of token
    ids, which lets a Hugging Face tokeniser and a tiktoken encoding be used
    through the same interface.
    """
    tokens = np.array([len(encode(s)) for s in sentences], dtype=float)
    words = np.array([len(s.split()) for s in sentences], dtype=float)
    nbytes = np.array([len(s.encode("utf-8")) for s in sentences], dtype=float)
    return Counts(tokens=tokens, words=words, nbytes=nbytes)


def pooled_ratio(target: Counts, english: Counts) -> float:
    """Token-count premium: total target tokens / total English tokens.

    Pooled rather than averaged per sentence, so that long sentences count
    for as much as they cost. Both arrays must be aligned by sentence.
    """
    return float(target.tokens.sum() / english.tokens.sum())


def bootstrap_ratio(
    target: Counts,
    english: Counts,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20261119,
) -> tuple[float, float, float]:
    """Paired bootstrap over sentences for the token-count premium.

    Resamples sentence indices with replacement, recomputing the pooled ratio
    each time, and returns (point estimate, lower bound, upper bound) at the
    given alpha. The pairing is preserved because the same index is drawn for
    both languages, which is the whole reason FLORES is used here.
    """
    rng = np.random.default_rng(seed)
    n = len(target.tokens)
    idx = rng.integers(0, n, size=(n_resamples, n))
    num = target.tokens[idx].sum(axis=1)
    den = english.tokens[idx].sum(axis=1)
    draws = num / den
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return pooled_ratio(target, english), float(lo), float(hi)


def bootstrap_fertility(
    counts: Counts,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20261119,
) -> tuple[float, float, float]:
    """Bootstrap interval for tokens per word, for one language."""
    rng = np.random.default_rng(seed)
    n = len(counts.tokens)
    idx = rng.integers(0, n, size=(n_resamples, n))
    draws = counts.tokens[idx].sum(axis=1) / counts.words[idx].sum(axis=1)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return counts.fertility(), float(lo), float(hi)

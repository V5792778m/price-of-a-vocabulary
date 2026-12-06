"""Kencorpus preparation for Phase Two.

Kencorpus ships as one parquet file of documents with a `language` column.
That column is not wholly reliable: a small number of documents labelled
Swahili are in fact Luhya, which this module detects and removes rather than
silently training on. Everything it discards is counted and reported, because
a corpus statistic nobody checked is the kind of thing a data card exists to
prevent.

Sentence segmentation is deliberately crude — split on terminal punctuation,
keep anything with at least three words. A heavier segmenter would be tuned
for English and is not obviously better on Kiswahili prose.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

# Function words that are common in Kiswahili and rare in Luhya varieties.
SWAHILI_MARKERS = {
    "na", "ya", "ni", "kwa", "wa", "katika", "kuwa", "hii", "zaidi", "ambayo",
    "lakini", "kama", "yake", "hiyo", "wake", "sana", "pia", "hata", "kwamba",
}
# Markers characteristic of Luhya varieties, which share some orthography with
# Kiswahili but little of its function-word inventory.
LUHYA_MARKERS = {
    "khu", "nende", "bwa", "khuba", "ne", "mu", "eshi", "obu", "lwa", "khw",
    "nio", "buli", "omu", "aba", "ye", "yo", "khulwa", "nga",
}

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class CorpusReport:
    """What preparation did, in numbers a data card can quote directly."""

    documents_in: int
    documents_kept: int
    documents_dropped_language: int
    sentences: int
    words: int

    def as_dict(self) -> dict:
        return {
            "documents_in": self.documents_in,
            "documents_kept": self.documents_kept,
            "documents_dropped_language": self.documents_dropped_language,
            "sentences": self.sentences,
            "words": self.words,
        }


def swahili_score(text: str) -> float:
    """Return (Swahili marker hits - Luhya marker hits) / tokens examined.

    Positive means the document looks like Kiswahili, negative like Luhya.
    Deliberately simple: this is a contamination filter, not a language
    identifier, and it only has to separate two known candidates.
    """
    words = [w.strip(".,;:!?\"'()").lower() for w in text.split()[:400]]
    if not words:
        return 0.0
    sw = sum(1 for w in words if w in SWAHILI_MARKERS)
    lu = sum(1 for w in words if w in LUHYA_MARKERS or w.startswith("khu"))
    return (sw - lu) / len(words)


def split_sentences(text: str, min_words: int = 3) -> list[str]:
    """Split a document into sentences of at least `min_words` words."""
    parts = SENTENCE_SPLIT.split(str(text).replace("\n", " "))
    return [p.strip() for p in parts if len(p.split()) >= min_words]


def prepare(
    parquet_path: str,
    language: str = "Swahili",
    min_score: float = 0.0,
) -> tuple[list[str], CorpusReport]:
    """Load Kencorpus, keep one language, drop mislabelled documents, segment.

    Returns the sentence list and a report of what was kept and discarded.
    `min_score` is the threshold on `swahili_score`; documents at or below it
    are treated as mislabelled and removed.
    """
    df = pd.read_parquet(parquet_path)
    sel = df[df["language"] == language]
    documents_in = len(sel)

    scores = sel["text"].astype(str).map(swahili_score)
    kept = sel[scores > min_score]
    dropped = documents_in - len(kept)

    sentences: list[str] = []
    for text in kept["text"].astype(str):
        sentences.extend(split_sentences(text))

    report = CorpusReport(
        documents_in=documents_in,
        documents_kept=len(kept),
        documents_dropped_language=dropped,
        sentences=len(sentences),
        words=sum(len(s.split()) for s in sentences),
    )
    return sentences, report

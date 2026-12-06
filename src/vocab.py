"""Vocabulary extension: train a Kiswahili BPE and graft its best pieces on.

The procedure is the one section 7.2 of the proposal describes. A byte-level
BPE tokeniser is trained on the Kiswahili corpus; the pieces it learns that
the base vocabulary lacks are ranked by the order BPE learned them, which is
a frequency ordering; the top N are added to the base tokeniser.

How many to add is settled by measurement rather than assumption, which is
what `fertility_curve` is for: it builds several candidate sizes and reports
what each does to Kiswahili fertility, so the smallest extension that is
within a tolerance of the best can be chosen on evidence.

Nothing here touches model weights. Fertility is a property of the tokeniser
alone, so every number this module produces is available before any training
run and holds whether or not that run succeeds.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from tokenizers import ByteLevelBPETokenizer


def train_kiswahili_bpe(
    sentences: list[str],
    vocab_size: int,
    work_dir: str,
    min_frequency: int = 2,
) -> ByteLevelBPETokenizer:
    """Train a byte-level BPE tokeniser on the corpus and return it.

    Byte-level is chosen to match the base tokenisers under consideration, so
    that learned pieces use the same alphabet and graft on cleanly.
    """
    os.makedirs(work_dir, exist_ok=True)
    corpus_path = os.path.join(work_dir, "kiswahili.txt")
    with open(corpus_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(sentences))

    tok = ByteLevelBPETokenizer()
    tok.train(
        files=[corpus_path],
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<pad>", "<unk>"],
    )
    return tok


def candidate_pieces(trained: ByteLevelBPETokenizer, base_vocab: set[str]) -> list[str]:
    """Pieces the trained tokeniser learned that the base vocabulary lacks.

    Returned in learned order, which for BPE is a frequency ordering: the
    earliest merges are the commonest sequences. Single characters are kept
    out, since the base vocabulary already covers the byte alphabet and an
    extension made of single characters would buy nothing.
    """
    vocab = trained.get_vocab()
    ordered = sorted(vocab.items(), key=lambda kv: kv[1])
    return [
        piece
        for piece, _ in ordered
        if piece not in base_vocab
        and len(piece.strip("Ġ")) > 1
        and not (piece.startswith("<") and piece.endswith(">"))
    ]


@dataclass
class CurvePoint:
    """One candidate extension size and what it achieved."""

    added: int
    fertility: float
    premium: float
    reduction_of_gap: float


def fertility_curve(
    base_tokeniser,
    pieces: list[str],
    sizes: list[int],
    swh_sentences: list[str],
    eng_sentences: list[str],
) -> list[CurvePoint]:
    """Measure Kiswahili fertility and premium at each candidate size.

    `base_tokeniser` is mutated by `add_tokens`, so a fresh copy is loaded per
    size by the caller if independence matters; here sizes are evaluated in
    ascending order and each extension is a superset of the one before, which
    is what makes the curve meaningful.

    `reduction_of_gap` is the share of the original premium-minus-one that the
    extension removes — the quantity the success criterion in section 8.1 is
    written against.
    """
    def counts(tok, sents):
        return sum(len(tok.encode(s, add_special_tokens=False)) for s in sents)

    eng_tokens = counts(base_tokeniser, eng_sentences)
    swh_tokens_0 = counts(base_tokeniser, swh_sentences)
    words = sum(len(s.split()) for s in swh_sentences)
    premium_0 = swh_tokens_0 / eng_tokens
    gap_0 = premium_0 - 1.0

    out = [
        CurvePoint(
            added=0,
            fertility=swh_tokens_0 / words,
            premium=premium_0,
            reduction_of_gap=0.0,
        )
    ]

    added_so_far = 0
    for size in sizes:
        to_add = pieces[added_so_far:size]
        if to_add:
            base_tokeniser.add_tokens(to_add)
            added_so_far = size
        swh_tokens = counts(base_tokeniser, swh_sentences)
        eng_now = counts(base_tokeniser, eng_sentences)
        premium = swh_tokens / eng_now
        out.append(
            CurvePoint(
                added=size,
                fertility=swh_tokens / words,
                premium=premium,
                reduction_of_gap=(gap_0 - (premium - 1.0)) / gap_0 if gap_0 else 0.0,
            )
        )
    return out


def choose_extension(curve: list[CurvePoint], tolerance: float = 0.01) -> CurvePoint:
    """Smallest extension whose premium is within `tolerance` of the best.

    Expressed as an absolute difference in the premium ratio, so a tolerance
    of 0.01 means "within one hundredth of a ratio point of the best result".
    Smaller is preferred because every added token costs embedding parameters
    that must be trained.
    """
    best = min(c.premium for c in curve)
    eligible = [c for c in curve if c.premium <= best + tolerance]
    return min(eligible, key=lambda c: c.added)

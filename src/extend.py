"""Proper byte-level BPE vocabulary extension.

The obvious approach — `tokenizer.add_tokens(pieces)` — does not work for a
byte-level BPE tokeniser. Added tokens are matched against the raw input
string before byte-level pre-tokenisation, so a piece like "Ġkwa" can never
fire, because no input text contains that literal character. Pieces without
the space marker do fire, but only as mid-word substring matches, which
produces a fertility improvement that is an artefact rather than a
vocabulary extension.

What follows extends the tokeniser where the extension belongs: in the BPE
merge table. New merges learned from the Kiswahili corpus are appended to the
base merge list in the order BPE learned them, with each merge admitted only
if both of its parts are already in the vocabulary at that point, so the
table stays internally consistent. The result is a tokeniser that segments
Kiswahili with the new pieces and segments everything else exactly as the
base tokeniser did.
"""

from __future__ import annotations

import json
import os

from tokenizers import Tokenizer, models


def dump_bpe(tokeniser, out_dir: str) -> tuple[str, str]:
    """Write a fast tokeniser's BPE vocab.json and merges.txt to `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    tokeniser.backend_tokenizer.model.save(out_dir)
    return os.path.join(out_dir, "vocab.json"), os.path.join(out_dir, "merges.txt")


def read_merges(path: str) -> list[tuple[str, str]]:
    """Read a merges.txt, skipping its version header if present."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("#version"):
                continue
            parts = line.split(" ")
            if len(parts) == 2:
                out.append((parts[0], parts[1]))
    return out


def extend_bpe(
    base_tokeniser,
    trained_merges: list[tuple[str, str]],
    n_new: int,
    work_dir: str,
    priority: str = "append",
):
    """Return a copy of `base_tokeniser` with up to `n_new` merges added.

    Merges are taken from `trained_merges` in order and admitted only when
    both parts are already present in the growing vocabulary and the merged
    piece is new. Returns (tokeniser, pieces_added, permutation). `permutation[i]` is the
    base-vocabulary id whose embedding row belongs at position i, or -1 where
    the piece is new and needs initialising.

    `priority` decides where the new merges sit in the table, and it matters
    more than anything else here. BPE applies merges in table order, so
    "append" gives the new Kiswahili merges the lowest priority and the base
    merges consume the characters first — the extension then barely fires.
    "prepend" gives them the highest priority, so Kiswahili pieces form before
    the English-fitted merges get a chance. Prepending risks damaging other
    languages, which is exactly why the protocol measures English alongside.
    """
    vocab_path, merges_path = dump_bpe(base_tokeniser, os.path.join(work_dir, "base"))
    with open(vocab_path, encoding="utf-8") as fh:
        vocab: dict[str, int] = json.load(fh)
    merges = read_merges(merges_path)

    base_merge_set = set(merges)
    next_id = max(vocab.values()) + 1
    added: list[str] = []
    new_merges: list[tuple[str, str]] = []

    for a, b in trained_merges:
        if len(added) >= n_new:
            break
        if (a, b) in base_merge_set:
            continue
        if a not in vocab or b not in vocab:
            continue
        piece = a + b
        if piece in vocab:
            continue
        vocab[piece] = next_id
        next_id += 1
        new_merges.append((a, b))
        base_merge_set.add((a, b))
        added.append(piece)

    merges = new_merges + merges if priority == "prepend" else merges + new_merges

    if priority == "prepend":
        # `tokenizers` derives merge rank from vocabulary id order, not from the
        # order merges are listed, so new pieces holding the highest ids never
        # fire however the list is arranged. Ids are therefore reassigned so
        # that id order matches merge order. The permutation is returned with
        # the tokeniser: the model's embedding rows must be reordered to match,
        # which is exact for every base piece and leaves only genuinely new
        # pieces needing initialisation.
        singles = [p for p in vocab if len(p) == 1]
        ordered_pieces = singles + [a + b for a, b in merges]
        seen, final = set(), []
        for p in ordered_pieces:
            if p in vocab and p not in seen:
                seen.add(p)
                final.append(p)
        final += [p for p in vocab if p not in seen]
        old_ids = {p: vocab[p] for p in final}
        vocab = {p: i for i, p in enumerate(final)}
        permutation = [old_ids[p] for p in final]
    else:
        permutation = list(range(len(vocab)))

    model = models.BPE(
        vocab=vocab,
        merges=merges,
        byte_fallback=False,
        fuse_unk=False,
    )
    new_backend = Tokenizer(model)
    new_backend.pre_tokenizer = base_tokeniser.backend_tokenizer.pre_tokenizer
    new_backend.decoder = base_tokeniser.backend_tokenizer.decoder
    if base_tokeniser.backend_tokenizer.normalizer is not None:
        new_backend.normalizer = base_tokeniser.backend_tokenizer.normalizer
    return new_backend, added, permutation


def encode_len(backend: Tokenizer, text: str) -> int:
    """Token count for one string under a raw `tokenizers` Tokenizer."""
    return len(backend.encode(text).ids)

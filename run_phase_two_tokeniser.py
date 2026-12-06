"""Phase Two, tokeniser half: build candidate vocabularies and measure them.

CPU only, and the result holds whether or not the finetuning that follows
succeeds: fertility is a property of the tokeniser alone, fixed the moment
the vocabulary is extended.

Usage:
    python3 -I run_phase_two_tokeniser.py <kencorpus_parquet> <flores_devtest_dir> <out_dir>
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from transformers import AutoTokenizer  # noqa: E402

from corpus import prepare  # noqa: E402
from extend import encode_len, extend_bpe, read_merges  # noqa: E402
from fertility import read_flores  # noqa: E402
from vocab import train_kiswahili_bpe  # noqa: E402

BASE = "Qwen/Qwen2.5-0.5B"
SIZES = [2000, 4000, 8000, 12000, 16000]
TRAINED_VOCAB = 40000


def main(parquet: str, devtest_dir: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(out_dir, "_work")
    os.makedirs(os.path.join(work, "trained"), exist_ok=True)

    sentences, report = prepare(parquet, "Swahili")
    print("corpus:", report.as_dict())

    trained = train_kiswahili_bpe(sentences, vocab_size=TRAINED_VOCAB, work_dir=work)
    trained.save_model(os.path.join(work, "trained"))
    merges = read_merges(os.path.join(work, "trained", "merges.txt"))
    print(f"merges learned from Kiswahili: {len(merges)}")

    base = AutoTokenizer.from_pretrained(BASE)
    swh = read_flores(os.path.join(devtest_dir, "swh_Latn.devtest"))
    eng = read_flores(os.path.join(devtest_dir, "eng_Latn.devtest"))
    luo = read_flores(os.path.join(devtest_dir, "luo_Latn.devtest"))
    words = sum(len(s.split()) for s in swh)

    def base_count(texts):
        return sum(len(base.encode(t, add_special_tokens=False)) for t in texts)

    eng0, swh0, luo0 = base_count(eng), base_count(swh), base_count(luo)
    premium0 = swh0 / eng0
    gap0 = premium0 - 1.0
    print(f"base premium {premium0:.4f}  fertility {swh0 / words:.4f}")

    rows = [
        {
            "added": 0,
            "fertility": round(swh0 / words, 4),
            "premium": round(premium0, 4),
            "gap_closed": 0.0,
            "english_change": 0.0,
            "dholuo_change": 0.0,
        }
    ]
    print(f"\n{'added':>7} {'fertility':>10} {'premium':>9} {'gap closed':>11} "
          f"{'english':>9} {'dholuo':>8}")
    for n in SIZES:
        tok, added, _perm = extend_bpe(base, merges, n, work, priority="append")
        s = sum(encode_len(tok, t) for t in swh)
        e = sum(encode_len(tok, t) for t in eng)
        l = sum(encode_len(tok, t) for t in luo)
        premium = s / e
        rows.append(
            {
                "added": len(added),
                "fertility": round(s / words, 4),
                "premium": round(premium, 4),
                "gap_closed": round((gap0 - (premium - 1.0)) / gap0, 4),
                "english_change": round((e - eng0) / eng0, 5),
                "dholuo_change": round((l - luo0) / luo0, 5),
            }
        )
        r = rows[-1]
        print(f"{r['added']:7d} {r['fertility']:10.3f} {r['premium']:9.3f} "
              f"{r['gap_closed']:10.1%} {r['english_change']:+8.2%} "
              f"{r['dholuo_change']:+7.2%}")

    # Ceiling: what a vocabulary fitted to Kiswahili alone achieves. Not a
    # candidate — it would destroy the model's other languages — but it bounds
    # what any extension could recover, which is what makes a 9% result
    # interpretable rather than merely disappointing.
    ceiling = sum(len(trained.encode(t).tokens) for t in swh) / words
    print(f"\nceiling: Kiswahili-only tokeniser reaches fertility {ceiling:.3f} "
          f"against base {swh0 / words:.3f}")

    out = {
        "base_model": BASE,
        "corpus": report.as_dict(),
        "merges_learned": len(merges),
        "curve": rows,
        "kiswahili_only_ceiling_fertility": round(ceiling, 4),
        "note": (
            "Extension grafts learned merges onto the base merge table. See the "
            "README for three implementation traps, each of which produces a "
            "plausible wrong answer rather than an error."
        ),
    }
    with open(os.path.join(out_dir, "phase_two_curve.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {out_dir}/phase_two_curve.json")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])

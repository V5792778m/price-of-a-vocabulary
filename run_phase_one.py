"""Phase One: measure the tokenisation premium for Kenyan languages.

Runs every tokeniser in the survey over the FLORES-200 devtest split for
English, Kiswahili and Dholuo, and writes a results table with bootstrap
intervals. CPU only; no model weights are loaded, only tokenisers.

Usage: python3 -I run_phase_one.py <flores_devtest_dir> <output_dir>
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import pandas as pd  # noqa: E402

from fertility import (  # noqa: E402
    bootstrap_fertility,
    bootstrap_ratio,
    count_sentences,
    pooled_ratio,
    read_flores,
)

LANGS = {"eng_Latn": "English", "swh_Latn": "Kiswahili", "luo_Latn": "Dholuo"}

# Seven tokenisers. Three are the candidate base models of section 7.2; two are
# fitted to African languages as a reference point for what a regionally fitted
# vocabulary achieves; two are commercial, included only so these figures can be
# lined up against the published work of Ahia et al. and Petrov et al.
HF_TOKENISERS = [
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B", "candidate base model"),
    ("Llama-3.2-1B", "unsloth/Llama-3.2-1B", "candidate base model"),
    ("BLOOM-560m", "bigscience/bloom-560m", "candidate base model"),
    ("AfroXLMR", "Davlan/afro-xlmr-base", "fitted to African languages"),
    ("AfriMT5-swa", "masakhane/afrimt5_en_swa_news", "fitted to African languages"),
]
TIKTOKEN_ENCODINGS = [
    ("GPT-4o (o200k)", "o200k_base", "commercial reference"),
    ("GPT-4 (cl100k)", "cl100k_base", "commercial reference"),
]


def load_encoders():
    """Return [(display name, encode callable, role)] for the whole survey."""
    from transformers import AutoTokenizer
    import tiktoken

    out = []
    for name, repo, role in HF_TOKENISERS:
        tok = AutoTokenizer.from_pretrained(repo)
        out.append((name, lambda s, t=tok: t.encode(s, add_special_tokens=False), role))
    for name, enc_name, role in TIKTOKEN_ENCODINGS:
        enc = tiktoken.get_encoding(enc_name)
        out.append((name, lambda s, e=enc: e.encode(s), role))
    return out


def main(devtest_dir: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    sentences = {
        code: read_flores(os.path.join(devtest_dir, f"{code}.devtest"))
        for code in LANGS
    }
    n = {k: len(v) for k, v in sentences.items()}
    assert len(set(n.values())) == 1, f"splits are not aligned: {n}"
    print(f"{list(n.values())[0]} parallel sentences per language")

    rows = []
    for name, encode, role in load_encoders():
        counts = {code: count_sentences(encode, sentences[code]) for code in LANGS}
        eng = counts["eng_Latn"]
        for code, label in LANGS.items():
            c = counts[code]
            fert, f_lo, f_hi = bootstrap_fertility(c)
            if code == "eng_Latn":
                ratio, r_lo, r_hi = 1.0, 1.0, 1.0
            else:
                ratio, r_lo, r_hi = bootstrap_ratio(c, eng)
            rows.append(
                {
                    "tokeniser": name,
                    "role": role,
                    "language": label,
                    "tokens": int(c.tokens.sum()),
                    "fertility": round(fert, 4),
                    "fertility_lo": round(f_lo, 4),
                    "fertility_hi": round(f_hi, 4),
                    "premium": round(ratio, 4),
                    "premium_lo": round(r_lo, 4),
                    "premium_hi": round(r_hi, 4),
                    "bytes_per_token": round(c.bytes_per_token(), 4),
                }
            )
            print(
                f"  {name:16s} {label:10s} fertility {fert:5.2f} "
                f"[{f_lo:.2f},{f_hi:.2f}]  premium {ratio:5.3f} [{r_lo:.3f},{r_hi:.3f}]"
            )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "phase_one_fertility.csv"), index=False)
    meta = {
        "data": "FLORES-200 devtest",
        "languages": list(LANGS),
        "sentences_per_language": list(n.values())[0],
        "bootstrap_resamples": 10000,
        "bootstrap_seed": 20261119,
        "tokenisers": [r[0] for r in HF_TOKENISERS] + [r[0] for r in TIKTOKEN_ENCODINGS],
    }
    with open(os.path.join(out_dir, "phase_one_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"\nwrote {len(df)} rows to {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

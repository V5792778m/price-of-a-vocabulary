"""Train one condition of the three-arm design.

    A  base model, untouched                       (no training)
    B  base vocabulary, finetuned                  (LoRA)
    C  extended vocabulary, finetuned              (LoRA, identical data/steps)

B and C must see the identical corpus for the identical number of steps, or
the comparison between them means nothing. That identity is enforced here by
taking the same slice of the same shuffled corpus with the same seed.

Constraint worth stating plainly: this runs on CPU. The new embedding rows in
condition C are initialised from the mean of the sub-token embeddings they
replace, which gives each new token a sensible starting point, but they are
not further trained — training the full embedding matrix is 136M parameters
and out of reach without an accelerator. The comparison is therefore between
LoRA-adapted models that differ in their vocabulary, which is still the
ablation the design needs, with a weaker condition C than a GPU run would
produce. Noted in the model card rather than hidden.

Usage:
    python3 -I train_condition.py B <kencorpus> <flores_devtest> <out_dir>
    python3 -I train_condition.py C <kencorpus> <flores_devtest> <out_dir>
"""

import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from corpus import prepare  # noqa: E402
from extend import extend_bpe, read_merges  # noqa: E402
from vocab import train_kiswahili_bpe  # noqa: E402

BASE = "Qwen/Qwen2.5-0.5B"
N_SENTENCES = 6000
MAX_LEN = 192
BATCH = 4
LR = 2e-4
SEED = 20261119
EXTENSION = 16000


class Sentences(Dataset):
    """Tokenised sentences, padded to a fixed length, labels masked on pad."""

    def __init__(self, texts, tok, max_len):
        self.enc = [
            tok(t, truncation=True, max_length=max_len, padding="max_length",
                return_tensors="pt")
            for t in texts
        ]

    def __len__(self):
        return len(self.enc)

    def __getitem__(self, i):
        e = self.enc[i]
        ids = e["input_ids"][0]
        mask = e["attention_mask"][0]
        labels = ids.clone()
        labels[mask == 0] = -100
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def build_extended(base_tok, sentences, work_dir):
    """Return (extended tokeniser, added pieces) for condition C."""
    os.makedirs(os.path.join(work_dir, "trained"), exist_ok=True)
    trained = train_kiswahili_bpe(sentences, vocab_size=40000, work_dir=work_dir)
    trained.save_model(os.path.join(work_dir, "trained"))
    merges = read_merges(os.path.join(work_dir, "trained", "merges.txt"))
    backend, added, _perm = extend_bpe(base_tok, merges, EXTENSION, work_dir)
    return backend, added


def mean_init_new_rows(model, base_tok, added, backend):
    """Initialise each new embedding row from the pieces it replaces.

    A new token's starting vector is the mean of the base-vocabulary tokens
    that the base tokeniser would have produced for the same string, so the
    token begins life consistent with how the model already represented it.
    """
    emb = model.get_input_embeddings().weight.data
    n_old = emb.shape[0]
    for i, piece in enumerate(added):
        text = backend.decode(backend.encode(piece).ids)
        ids = base_tok.encode(text, add_special_tokens=False)
        ids = [j for j in ids if j < n_old]
        if ids:
            emb[n_old + i] = emb[ids].mean(dim=0)


def main(condition, kencorpus, devtest, out_dir):
    torch.manual_seed(SEED)
    random.seed(SEED)
    os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(out_dir, "_work")

    sentences, report = prepare(kencorpus, "Swahili")
    random.shuffle(sentences)
    train_texts = sentences[:N_SENTENCES]
    print(f"condition {condition}: {len(train_texts)} sentences of "
          f"{report.sentences} available", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)

    added = []
    if condition == "C":
        backend, added = build_extended(tok, sentences, work)
        tok_path = os.path.join(out_dir, "tokeniser")
        os.makedirs(tok_path, exist_ok=True)
        backend.save(os.path.join(tok_path, "tokenizer.json"))
        model.resize_token_embeddings(len(tok) + len(added))
        mean_init_new_rows(model, tok, added, backend)
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast(
            tokenizer_file=os.path.join(tok_path, "tokenizer.json"),
            pad_token=tok.pad_token, eos_token=tok.eos_token,
        )
        print(f"extended vocabulary by {len(added)} pieces", flush=True)

    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    ds = Sentences(train_texts, tok, MAX_LEN)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=False)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=LR
    )

    model.train()
    t0 = time.time()
    losses = []
    for step, batch in enumerate(dl):
        out = model(**batch)
        out.loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(out.loss.item())
        if step % 25 == 0:
            rate = (step + 1) * BATCH / max(time.time() - t0, 1e-9)
            print(f"  step {step:5d}/{len(dl)}  loss {out.loss.item():.4f}  "
                  f"{rate:.2f} samples/s", flush=True)

    model.save_pretrained(os.path.join(out_dir, "adapter"))
    meta = {
        "condition": condition,
        "base": BASE,
        "sentences": len(train_texts),
        "steps": len(dl),
        "batch": BATCH,
        "max_len": MAX_LEN,
        "lr": LR,
        "seed": SEED,
        "vocabulary_added": len(added),
        "minutes": round((time.time() - t0) / 60, 1),
        "loss_first_50": round(sum(losses[:50]) / max(len(losses[:50]), 1), 4),
        "loss_last_50": round(sum(losses[-50:]) / max(len(losses[-50:]), 1), 4),
        "embedding_rows_trained": False,
        "note": "CPU run; new embedding rows mean-initialised but not trained.",
    }
    with open(os.path.join(out_dir, "train_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])

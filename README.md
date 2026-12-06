# The Price of a Vocabulary

**Tokenisation and Compression for Kenyan Languages**

Dr. Vincent Nyongesa Marani · Department of Mathematics, Kibabii University
Google DeepMind AI Research Foundations · AIMS Kenya Cohort 2

---

## What this is

Users of Kenyan languages pay a tokenisation premium: a subword tokeniser
fitted to English cuts Kiswahili and Dholuo into more pieces, so the same
meaning costs more tokens, more context and more money. That premium is
established in the literature. What this project asks is whether it can be
reduced on a small open model a Kenyan institution can actually run, and what
compressing such a model to fit local hardware costs each language.

Three objectives:

1. Measure tokeniser fertility for English, Kiswahili and Dholuo across small
   open models, establishing the baseline premium of the model to be adapted.
2. Reduce that premium for Kiswahili by vocabulary extension and low-rank
   finetuning, establishing against a control what the extension contributed.
3. Measure quality degradation under quantisation, by language, and test
   whether it runs larger for Kenyan languages than for English.

## Status of the work

Stated plainly, because a reader is entitled to know which numbers in this
repository were produced and which were not.

| Stage | Status | Evidence in this repository |
|---|---|---|
| Phase One — fertility across seven tokenisers, three languages | **Run in full** | `results/phase_one_fertility.csv`, with 10,000-resample bootstrap intervals |
| Phase Two, tokeniser half — Kiswahili BPE, vocabulary extension curve | **Run in full** | `results/phase_two_curve.json` |
| Phase Two, quality half — the three finetuning arms A, B and C | **Not run** | code in `train_condition.py` and notebook 2; needs a GPU |
| Phase Three — quantisation degradation by language | **Not run** | code in notebook 3; needs a GPU |

The two unexecuted stages were blocked on accelerator access, not on method:
a single forward and backward pass on four sequences of 192 tokens exceeded
nine minutes on the available CPU, which puts one training arm at roughly 100
hours. The notebooks are written against a free Colab or Kaggle runtime and
run unchanged there.

What this means for the claims. The fertility results and the vocabulary
extension finding stand on measurements made here. No claim is made in this
repository about downstream quality, about what the extension does to model
accuracy, or about quantisation damage by language, because those experiments
have not been performed. The proposal's bits-per-byte comparisons across arms
A, B and C remain open.

## Reproducing every figure

```bash
pip install -r requirements.txt
bash scripts/get_data.sh                 # FLORES-200 and Kencorpus
python3 run_phase_one.py data/flores200_dataset/devtest results
python3 run_phase_two_tokeniser.py data/kencorpus/train.parquet \
        data/flores200_dataset/devtest results
```

Phase One and the tokeniser half of Phase Two need no accelerator. The
finetuning and quantisation stages (notebooks 2 and 3) need a GPU and are
written for a free Colab runtime.

## Results so far

Phase One, FLORES-200 devtest, 1,012 parallel sentences per language, 10,000
paired bootstrap resamples. Premium is tokens for the Kiswahili or Dholuo
sentence divided by tokens for the English sentence of identical content.

| Tokeniser | Kiswahili | Dholuo |
|---|---|---|
| Qwen2.5-0.5B | 1.936 [1.917, 1.956] | 1.807 [1.785, 1.829] |
| Llama-3.2-1B | 1.931 [1.912, 1.950] | 1.814 [1.791, 1.836] |
| GPT-4 (cl100k) | 1.954 [1.935, 1.974] | 1.822 [1.799, 1.844] |
| GPT-4o (o200k) | 1.486 [1.472, 1.500] | 1.676 [1.656, 1.696] |
| BLOOM-560m | 1.244 [1.233, 1.256] | 1.670 [1.649, 1.690] |
| AfriMT5-swa | 1.243 [1.232, 1.254] | 1.405 [1.388, 1.422] |
| AfroXLMR | 1.160 [1.151, 1.170] | 1.509 [1.491, 1.527] |

Three things follow. Qwen2.5-0.5B is the right base model to adapt, because
its premium of 1.94 leaves a gap of 0.94 to work with, where BLOOM's 1.24
leaves 0.24 against an achievable floor near 1.16. OpenAI reduced the
Kiswahili premium from 1.95 to 1.49 between GPT-4 and GPT-4o. And the
tokenisers built for African languages serve Kiswahili far better than Dholuo,
which is the same asymmetry that runs through this project: the languages with
corpora get served.

Phase Two, tokeniser half: extending the Qwen BPE merge table with merges
learned from Kiswahili closes about **9%** of that gap, with English
tokenisation unchanged to within 0.1%. A tokeniser trained on Kiswahili alone
reaches a fertility of 1.34 against the base model's 2.51, so the headroom is
large and the limit is the grafting method rather than the vocabulary.

Under the success criteria declared in the proposal, 9% is below the 25%
threshold, and the finding is reported as such.

## Three implementation traps

Recorded because each one produces a plausible wrong answer rather than an
error, and the first cost this project a result that looked three times better
than the truth.

**`add_tokens` does not extend a byte-level BPE vocabulary.** Added tokens are
matched against raw input text before byte-level pre-tokenisation, so a piece
like `Ġkwa` can never fire. Pieces without the space marker do fire, as
mid-word substring matches, which produces a large apparent fertility gain
that is an artefact. Measured that way the extension appeared to close 30–70%
of the gap. It closes 9%.

**Merge list order is not merge priority.** Appending learned merges to the
base merge table and prepending them give nearly identical results, because
`tokenizers` derives rank from vocabulary id order rather than from the
position of a merge in the list.

**Reassigning ids to match merge order does not fix it either**, because a new
merge can only fire once its parts have been formed, and the parts are
produced by base merges that now sit later in the ordering. The investigated
variant is kept in `src/extend.py` behind `priority="prepend"`, with the
embedding permutation it would require, and is documented as not working.

## Layout

```
src/            analysis module; notebooks and scripts call it, nothing is
                computed twice in two places
  fertility.py  tokenisation counts, premiums, paired bootstrap intervals
  corpus.py     Kencorpus loading, language-label filtering, segmentation
  vocab.py      training a Kiswahili BPE, candidate pieces, selection rule
  extend.py     byte-level BPE merge-table extension, and what fails
notebooks/      the three notebooks, in order
data/           evaluation set and corpus manifests (no redistributed text)
results/        generated tables and figures
cards/          data card and model card
```

## Data

FLORES-200 devtest, professionally translated parallel sentences, codes
`eng_Latn`, `swh_Latn`, `luo_Latn`. Held out from everything used for
tokeniser training or finetuning, enforced in code.

Kencorpus, CC-BY-4.0, for Kiswahili text. After removing 20 documents whose
language label is wrong — rows tagged Swahili that are Luhya — the corpus
gives 119,816 sentences and 1.5 million words of Kiswahili. Dholuo gives
38,853 sentences and 820,000 words. See `cards/data_card.md`.

No personal data is collected. No corpus text is redistributed here; the
scripts fetch from source.

## Intended use, and what this is not

The artefacts here are a demonstration of method. The adapter is a small model
finetuned for hours on a modest corpus, and it is not a product. Do not deploy
it to users as a finished system; do not quote any quality claim from it
without re-running the evaluation. See `cards/model_card.md`.

The fertility figures should not be cited as grounds for dropping a language
from a service. Every gap reported here travels with the reduction measured
against it, and that pairing is deliberate.

## Licence

Apache License 2.0 for the code. Kencorpus is CC-BY-4.0 and is not
redistributed. Any released adapter inherits the base model's licence.

## Contact

Issues and corrections: the repository issue tracker.
Dr. Vincent Nyongesa Marani, Department of Mathematics, Kibabii University.

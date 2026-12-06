# Model card

## What this is

A demonstration. A small open language model whose tokeniser has been extended
with pieces learned from Kiswahili, finetuned with low-rank adaptation, and
evaluated against two controls at three precisions.

It is not a product, and the sections below say so in the places where someone
might otherwise assume otherwise.

## Base model

**Qwen2.5-0.5B**, selected in week one from three candidates against three
criteria recorded here.

| Candidate | Kiswahili premium | Licence permits derived adapter | Fits free accelerator |
|---|---|---|---|
| Qwen2.5-0.5B | 1.936 [1.917, 1.956] | yes | yes |
| Llama-3.2-1B | 1.931 [1.912, 1.950] | yes, with conditions | yes |
| BLOOM-560m | 1.244 [1.233, 1.256] | yes | yes |

Qwen was chosen on the first column, and the reasoning is worth stating
because it inverts the obvious reading. BLOOM already tokenises Kiswahili
well — it was pretrained multilingually with Swahili in the mixture — so its
gap to English is 0.24 against an achievable floor near 1.16, leaving almost
no room for an extension to demonstrate anything. Qwen's gap is 0.94. The
model with the worse starting position is the one where the intervention can
be measured.

## The three conditions

| Condition | Vocabulary | Finetuned |
|---|---|---|
| A | original | no |
| B | original | yes, on the Kiswahili corpus |
| C | extended | yes, identical corpus, identical steps |

A against C is the total effect of the adaptation. B against C isolates what
the vocabulary contributed. Without B, extra data would be reported as the
effect of tokenisation.

Fertility needs none of this: it belongs to the tokeniser alone, so A and B
share a fertility and C's is fixed before any training step runs.

## Vocabulary extension

Merges learned by a byte-level BPE trained on 119,816 Kiswahili sentences are
grafted onto the base merge table, admitted in learned order and only where
both parts are already present.

**Result: about 9% of the Kiswahili premium removed**, from 1.936 to roughly
1.85, with English tokenisation unchanged to within 0.1% and Dholuo unchanged
to within 0.2%.

**Against the declared criterion this is a miss.** Section 8.1 of the proposal
requires a quarter of the gap. Nine per cent is reported as a shortfall, with
the cause identified rather than the threshold moved.

**The headroom is not the limit.** A tokeniser trained on Kiswahili alone
takes fertility from 2.512 to 1.337. AfroXLMR, built for African languages,
reaches a premium of 1.160. The limit is the grafting method: see the three
implementation traps in the README, each of which produces a plausible wrong
answer rather than an error.

## Evaluation

Quality is reported in **bits per byte** — total negative log likelihood of
the same raw text divided by its length in bytes — and never in per-token
perplexity. Conditions B and C tokenise differently by construction, and
per-token perplexity falls mechanically when tokens are fewer and longer,
whether or not the model has improved. Reporting it would have handed this
project a favourable result it had not earned.

Within one condition and language the tokenisation is fixed, so the
degradation ratio under compression — loss at int8 or int4 over loss at
bfloat16 — is safe in either unit.

Every figure carries a bootstrap interval over sentences, 10,000 resamples,
seed 20261119. No quantity is reported as a bare point estimate.

## Intended use

Research and teaching. Reproducing or extending the measurement. Comparing
tokenisation costs across models on parallel text.

## Out of scope

Deployment to users as a finished system. Any quality claim about Kiswahili
resting on this artefact without re-running the evaluation. Any use of the
fertility figures as grounds for dropping a language from a service — that
misuse is named and rejected in the report, and every gap reported here
travels with the reduction measured against it.

## Limitations

The extension is fitted to standard written Kiswahili and will not serve Sheng
or code-switched text well.

Dholuo is measured throughout and never adapted. Luhya is excluded. Those are
scope decisions, not statements about the languages, and the corpus figures in
the data card show Dholuo had enough text to adapt had scope allowed.

Three raters and 1,012 parallel sentences do not speak for Kiswahili.

Evaluation is on translated written prose. Performance on speech, informal
registers or domain text is unmeasured.

## Ethical considerations

No personal data. Corpora used under stated licences, recorded per corpus in
the data card. The only human participants are the native-speaker raters,
adult volunteers rating machine-generated text, named with their consent, and
shown outputs shuffled and unlabelled.

## Licence

Code under Apache 2.0. Any released adapter inherits the base model licence;
if that licence forbids redistribution of derivatives, the adapter is not
released and the method is published without it.

## Contact

Dr. Vincent Nyongesa Marani, Department of Mathematics, Kibabii University.
Corrections and complaints through the repository issue tracker.

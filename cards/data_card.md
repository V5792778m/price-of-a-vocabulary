# Data card

Two corpora, used for opposite reasons: one parallel, so differences between
languages belong to the language and not the content; one naturally occurring,
because anything derived from translation carries translationese into a
vocabulary trained on it.

---

## FLORES-200 (evaluation)

**Source** Official NLLB release, `dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz`.
Published with *No Language Left Behind* (Costa-jussà et al., 2022).

**Licence** CC-BY-SA 4.0.

**What it is** Professionally translated sentences, the same content in 200
languages. The codes used here are `eng_Latn`, `swh_Latn`, `luo_Latn`.

**Size used** devtest split, 1,012 sentences per language. The dev split is
reserved for pilots and calibration so devtest is touched once per reported
figure.

**Why this split** The nth line of every language file is a translation of the
nth line of every other. That alignment is what makes every comparison here
paired, and the bootstrap intervals resample sentence indices rather than
sentences, preserving it.

**Held out** From everything used for tokeniser training or finetuning. The
separation is enforced in code, not by intention.

**Who is represented** Professionally translated written prose, drawn from
Wikipedia-derived source material. Not speech, not informal registers, not
Sheng, not code-switching. A model evaluated on it is evaluated on edited
written language.

**Known limitations** Translationese: the Kiswahili and Dholuo sides are
translations of English source sentences, so their phrasing is pulled towards
English structure. This flatters any English-fitted tokeniser, which means the
premiums reported here are more likely understated than overstated.

---

## Kencorpus (Kiswahili text)

**Source** `huggingface.co/datasets/Kencorpus/KenCorpus_text`, from Wanjawa et
al. (2023), *Kencorpus: A Kenyan Language Corpus of Swahili, Dholuo and Luhya
for Natural Language Processing Tasks*.

**Licence** CC-BY-4.0, declared in the dataset card metadata. Worth noting for
anyone following: the licence does not render as a visible tag on the dataset
page and is not stated in the paper, which describes the corpus as being in
the public domain without naming a licence. It took reading the API response
to establish it. Attribution is required and is given here and in the report.

**Not redistributed** This repository ships a fetch script, not the text.

**Size as published** 3,787 documents across Swahili, Dholuo, Luhya varieties
and a Tweet collection.

**Size after preparation**

| Language | Documents | Sentences | Words |
|---|---|---|---|
| Swahili (after filtering) | 2,578 | 119,816 | 1,507,789 |
| Dholuo | 187 | 38,853 | 819,947 |
| Luhya varieties (combined) | 678 | 5,791 | 80,637 |

Sentences are segments of at least three words after splitting on terminal
punctuation.

**Label quality, and what was removed** The `language` column is not wholly
reliable. Twenty documents labelled Swahili are in fact Luhya — the
`Culture` genre rows in particular. They were detected with a
function-word scorer (`src/corpus.py`) and removed. The filter is a
contamination check between two known candidates, not a language identifier,
and it is deliberately simple so that what it does is inspectable. The 20
dropped documents are 0.8% of the Swahili rows.

The `language` column also carries `Tweet`, which is a genre rather than a
language. Those rows are excluded from the Kiswahili set rather than silently
mixed in.

**Who is represented** Community-contributed written text: creative writing
(2,206 documents), news (222), examination material (107), with small amounts
of education, poetry, culture and advertising. Contributors are not described
in the metadata.

**Who is missing** Recorded explicitly, because the extended vocabulary will
be fitted to whoever is in here:

- **Sheng speakers.** Urban mixed-code Kiswahili is how a great many young
  Kenyans write, and a curated corpus of standard Kiswahili holds little of
  it. The extended tokeniser risks being fitted to a register its likely users
  do not use.
- **Code-switching**, for the same reason. Real Kenyan text moves between
  English and Kiswahili inside a sentence; monolingual corpora strip that out.
- **Non-literate and older speakers**, absent from any text corpus by
  construction.
- **Regional varieties**, since written Kiswahili skews towards the coastal
  standard.
- **Luhya**, excluded from this project entirely, and **Dholuo**, measured but
  not adapted.

**Demographics** Speaker gender, age and location are not documented in the
source. They are unknown here, and recorded as unknown rather than assumed.

**Consent** Described by the authors as community-contributed. Per-document
consent status is not recorded in the metadata and cannot be verified
downstream.

**A correction to the project's own plan** The proposal stated that Dholuo is
measured but not adapted "for want of text". At 38,853 sentences Dholuo clears
the twenty-thousand-sentence floor the proposal sets for adaptation, nearly
twice over. The reason not to adapt it is therefore scope, not scarcity, and
the proposal has been corrected.

---

## Preparation, end to end

1. Fetch both corpora from source (`scripts/get_data.sh`).
2. Select the target language from Kencorpus by its `language` column.
3. Score every document for Kiswahili against Luhya markers; drop those
   scoring at or below zero, and count what was dropped.
4. Split into sentences on terminal punctuation; keep segments of three words
   or more.
5. Train the candidate vocabularies on that text; evaluate only on FLORES.

Every count in this card is produced by `src/corpus.py` and can be regenerated
by running it.

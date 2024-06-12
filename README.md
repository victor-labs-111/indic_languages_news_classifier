# indic-news-clf

News/topic classification in **Hindi** and **Tamil** with little labelled data,
using two IndicGLUE tasks. Questions:

1. How much does performance drop at small labelled-data budgets (100, 400, 1600, full)?
2. Does a multilingual encoder (mBERT) help over TF-IDF baselines when labels are scarce?
3. Multilingual training vs zero-shot transfer: can a model trained on Hindi
   classify Tamil (a different script) on a shared label?

## Data

| | Hindi | Tamil |
| --- | --- | --- |
| IndicGLUE config | `bbca.hi` (BBC Hindi articles) | `inltkh.ta` (iNLTK news headlines) |
| classes | 14 (BBC section tags, very skewed) | 3 (business, spirituality, tamil-cinema) |
| official splits | train 3,467 / test 866 | train 5,346 / val 669 / test 669 |
| training pool after cleaning | 3,456 | 5,294 |
| median length | ~2,100 chars / ~850 mBERT tokens | ~175 chars / ~75 mBERT tokens |

Files are the Hugging Face parquet copy of IndicGLUE
(`ai4bharat/indic_glue`, revision `6dcbebd`, 2024-01-04), checked by sha256 in
`scripts/download_data.py`. The original AI4Bharat download links used by the
older loading script no longer work. Tamil labels are stored as ints and mapped
through the 10-name list on the dataset card (1 = business, 5 = spirituality,
6 = tamil-cinema). Class counts: `results/class_support.csv`.

**Cleaning** (`indicclf/data.py`, numbers in `results/data_audit.json`): text
is NFC-normalised with collapsed whitespace. Training rows whose text also
appears in the test set are removed (Hindi 2, Tamil 15), then repeated rows
inside train (Hindi 9, Tamil 37). Test sets are never changed (Hindi test has 1
repeated text, kept). The Tamil validation split is not used.

**The two tasks are not comparable as "languages".** Hindi has 14 skewed
classes over long articles, Tamil 3 balanced-ish classes over short items.
Any Hindi vs Tamil gap mixes language, script, label scheme, class count,
text length and data source. Treat the per-language numbers separately.

## Method

* **Budgets** 100, 400, 1600 and full pool, **seeds** 0, 1, 2 (full: one run).
  `make_samples.py` writes every sample to `results/samples/` once. Sampling is
  stratified by label, at least one example per class, largest-remainder
  rounding. Every model reads the same files (plain random sampling dropped 2
  Hindi classes at budget 100).
* **TF-IDF + logistic regression** (C=10), word uni+bigrams or char_wb 2-4
  grams. Word tokens come from a whitespace split: sklearn's default
  `token_pattern` uses `\w`, which in Python doesn't match Devanagari/Tamil vowel
  signs, so it cuts words in half (`tests/test_data.py` shows it).
* **mBERT** (`bert-base-multilingual-cased`, revision `fdfce55`), fine-tuned on
  CPU with the word-embedding matrix frozen (full fine-tuning ran out of memory
  on 8 GB). lr 3e-5, batch 8, linear warmup 10%, 8 epochs for 100 examples, 3
  otherwise. Max length 128 tokens (Hindi) / 64 (Tamil). Only budgets 100 and
  400 (compute, see below).
* **Metric:** macro-F1 over the classes that have support in the test set. A
  class the model never predicts (e.g. because it wasn't in a 100-example
  sample) scores F1 = 0 and still counts. Computed from per-class tp/fp/fn
  counts in `indicclf/metrics.py`, tested against sklearn.
* Hyperparameters were fixed up front, nothing was tuned on the test sets.

## Results

`results/language_table.md` (mean macro-F1 over seeds, sd in `results/macro_f1.csv`):

| model | budget | Hindi | Tamil | mean | worst |
| --- | --- | ---: | ---: | ---: | --- |
| tfidf-word | 100 | 0.076 | 0.597 | 0.337 | hi |
| tfidf-char | 100 | 0.149 | 0.768 | 0.458 | hi |
| mbert | 100 | **0.210** | **0.843** | **0.526** | hi |
| mbert-joint | 100 | 0.057 | 0.745 | 0.401 | hi |
| tfidf-word | 400 | 0.177 | 0.783 | 0.480 | hi |
| tfidf-char | 400 | **0.246** | 0.886 | **0.566** | hi |
| mbert | 400 | 0.219 | **0.888** | 0.553 | hi |
| tfidf-word | 1600 | 0.275 | 0.882 | 0.578 | hi |
| tfidf-char | 1600 | **0.364** | **0.924** | **0.644** | hi |
| tfidf-word | full | 0.320 | 0.919 | 0.620 | hi |
| tfidf-char | full | **0.430** | **0.954** | **0.692** | hi |

![sample efficiency](results/sample_efficiency.png)

* **At 100 examples mBERT is clearly best** in both languages (Tamil 0.843 ±
  0.004 vs 0.768 ± 0.019 for char TF-IDF; Hindi 0.210 vs 0.149).
* **By 400 examples char TF-IDF catches up** (Tamil tie) or passes mBERT (Hindi
  0.246 vs 0.219). mBERT barely improves from 100 to 400 on Hindi. It only sees
  the first 128 tokens of each article (99.9% of Hindi test articles are
  truncated), while TF-IDF reads the whole thing.
* **Char n-grams beat word n-grams everywhere**, by the most at small budgets
  (Tamil 100: 0.768 vs 0.597). Tamil is agglutinative and word types are
  sparse, so subword pieces help.
* **Hindi macro-F1 is low mainly because of the rare classes.** At budget 400
  (seed 0) mBERT gets F1 0.72-0.83 on india/sport/entertainment, 0.63 on
  international and 0 on science, news and every smaller class
  (`results/errors.md`). Its most common mistakes are science → international,
  news → international and international ↔ india.

### Zero-shot transfer Hindi → Tamil

On the two classes the label sets share (entertainment ↔ tamil-cinema,
business ↔ business, `indicclf/labels.py`), trained on all 339 Hindi pool
examples of those classes and tested on the 475 matching Tamil test items:

| model | zero-shot hi→ta | Tamil-trained, same size (339) |
| --- | ---: | ---: |
| tfidf-word | 0.373 | 0.891 ± 0.006 |
| tfidf-char | 0.373 | 0.935 ± 0.004 |
| mbert | **0.892 ± 0.003** | 0.921 ± 0.003 |

TF-IDF has no shared features across Devanagari and Tamil script, so it just
predicts the majority class (0.373 = F1 of always saying "entertainment").
mBERT trained only on Hindi gets within 0.03 of a model trained on Tamil, so
the encoder's multilingual representation carries this (easy, 2-way) distinction
across scripts. This is a 2-class task with a loose mapping (BBC
"entertainment" is broader than "tamil-cinema"), not evidence about the full
14/3-class problems.

### Multilingual (joint) training: inconclusive

Training one mBERT on the Hindi and Tamil 100-example samples together (17
outputs, each language masked to its own labels) scored *lower* than separate
models (Hindi 0.057, Tamil 0.745 ± 0.123). **This comparison is confounded and I
wouldn't conclude anything from it.** The joint run has 200 examples, so the
epoch rule (`epochs_for`, 8 epochs only for ≤150 examples) gave it 3 epochs =
75 steps, while each monolingual 100-example run got 104 steps. The joint model
is undertrained, as the large seed variance on Tamil shows. A fair rerun needs
a matched number of updates per language.

## Compute

2-core CPU, no GPU (`results/compute.csv`). TF-IDF: seconds up to ~2.5 min (Hindi
full, word bigrams). mBERT: ~3.2 s/step for Hindi (128 tokens), ~1.6 s/step for Tamil
(64 tokens). One run takes 3-9 min, about 2.2 h for all 21 mBERT training runs
including evaluation. Larger mBERT budgets were skipped for time.

## Running

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py      # ~720 MB, mostly mBERT
python make_samples.py
python run_tfidf.py                  # ~11 min
bash scripts/run_all_bert.sh         # ~2.5 h on CPU
python summarize.py
pytest
```

## Caveats

* Script, language, label scheme, length and source are confounded between
  the two languages (see Data). With only two languages there is no way to
  separate a script effect from everything else.
* Tamil max length 64 truncates ~60% of test items (median 75 mBERT tokens,
  mBERT splits Tamil into many pieces). Hindi at 128 truncates almost
  everything. Longer inputs would likely help both, at a large CPU cost.
* The Tamil test set's 2 overlaps with validation don't matter here because
  validation isn't used.
* The data is a 2024 parquet conversion, not the original archive. Row counts
  and label sets match the split sizes recorded in the dataset's older
  `dataset_infos.json`.
* No hyperparameter search, 3 seeds only.

## Layout

```
indicclf/      data, sampling, metrics, labels, tfidf, bert, runs (records)
make_samples.py  run_tfidf.py  run_bert.py  summarize.py
scripts/       download_data.py, run_all_bert.sh
notebooks/     01_first_look.ipynb
results/       samples/, runs/*.json, tables, plot, errors.md
tests/
```

## References

* Kakwani et al. 2020, IndicNLPSuite: Monolingual Corpora, Evaluation Benchmarks and Pre-trained Multilingual Language Models for Indian Languages. Findings of EMNLP.
* Devlin et al. 2019, BERT. (mBERT checkpoint: google-bert/bert-base-multilingual-cased)
* Arora 2020, iNLTK: Natural Language Toolkit for Indic Languages.
* Pires, Schlinger, Garrette 2019, How multilingual is Multilingual BERT? ACL.

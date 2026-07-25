# Arabic punctuation restoration — full write-up of a Kaggle run

Code and notes from the Muraqqam Challenge (تحدي مُرقّم), a private Kaggle competition run
with the King Salman Global Academy for Arabic Language. The task: given Arabic prose with
every punctuation mark stripped out, put the marks back.

Finished **17th of 126** on the private leaderboard with **0.727 macro-F1** (public 0.698,
where we sat 27th — the private reshuffle moved us up ten places, which I'll come back to
because it's the most useful thing in here).

Everything below is written for the next person doing a token-classification competition on
a small dataset, including future me. It documents what worked, what didn't, and roughly how
much each thing was worth. The failures are the longer section on purpose.

---

## The task in five lines

- Input: `text`, Arabic prose with no punctuation. Target: `final_text`, the original.
- Scored on macro-F1 over 7 marks: `.` `،` `؟` `!` `:` `؛` `-`. "No punctuation" is excluded
  from the average, so an empty submission scores exactly 0.
- Each mark is scored independently per word gap, so a gap can legitimately hold two marks
  (`؟!` shows up 229 times in train) and you get credit on both.
- Training data: 611 documents, ~233k words. That is *small*. Test: 211 documents, 59k words.
- Rules: competition data only, open-source models only, all compute on Kaggle/Colab free
  tier, inference under 20 minutes.

Class counts in train tell you where the difficulty is: `،` 20,741 · `.` 8,942 · `:` 3,121 ·
`-` 2,292 · `؛` 2,233 · `!` 882 · `؟` 850. Macro-F1 weights all seven equally, so the 850
question marks matter exactly as much as the 20,741 commas.

---

## What the final solution actually is

Two layers, and the split between them is the single most important design decision here.

```
Layer 1 — Kaggle GPU. One small training notebook per backbone. Each one:
          TAPT (MLM warm-up on the competition's own raw text)
          -> 5-fold token classification, same seed-42 split every time
          -> overlap-averaged inference
          -> saves per-word probabilities as .npy (train OOF + test)

Layer 2 — any laptop, CPU, ~2 minutes. stack_ens.py reads those .npy files:
          per-mark greedy weight search + per-mark GBDT stacker + per-mark thresholds
          -> submission.csv
```

Nothing about layer 2 needs a GPU, and nothing about layer 1 needs to know about the other
models. Once the fold split is frozen (`KFold(n_splits=5, shuffle=True, random_state=42)`,
never touched again), every training run is an independent artifact producer, and combining
is a cheap offline experiment you can run fifty times in an evening.

That decoupling is why the score kept moving after GPU quota ran out. It also meant a
teammate could run a training notebook on their own quota and hand back a 6 MB `.npy` file
that dropped straight into the ensemble.

Per-model details are in [docs/method.md](docs/method.md).

---

## Score history

Single models first (5-fold OOF on train, plus public LB where we spent a submission on it):

| tag | backbone | notes | OOF (cross-fit) | OOF (full) | solo public LB |
|---|---|---|---|---|---|
| v10 | `aubmindlab/bert-large-arabertv02` | the anchor | 0.6754 | 0.6773 | 0.677 |
| v11 | `CAMeL-Lab/bert-base-arabic-camelbert-mix` | | 0.6278 | 0.6309 | 0.673 |
| v13 | `aubmindlab/bert-base-arabertv02` | 7 epochs, lr 3e-5 | 0.6660 | 0.6709 | 0.674 |
| v14 | `xlm-roberta-large` | different tokenizer family | 0.6641 | 0.6674 | — |
| v15 | large-arabertv02, train seed 43 | seed twin of v10 | 0.6728 | 0.6765 | — |
| v16 | `aubmindlab/araelectra-base-discriminator` | no TAPT (no MLM head) | 0.6334 | 0.6359 | — |
| v17 | large-arabertv02 + pseudo-labels r1 | teacher = 5-model ensemble | 0.6720 | 0.6758 | — |
| v18 | `UBC-NLP/ARBERTv2` | different pretraining corpus | 0.6609 | 0.6650 | — |
| v19 | large-arabertv02 + pseudo r2 | teacher = 7-model ensemble | 0.6729 | 0.6753 | — |
| v20 | xlm-r-large + pseudo r2 | | 0.6637 | 0.6672 | — |
| v21 | base-arabertv02 + pseudo | | 0.6661 | 0.6707 | — |
| v22 | araelectra + pseudo | | 0.6329 | 0.6375 | — |

Then the combiner, which is where the actual points came from:

| models in the stack | honest cross-fit | public LB | private LB |
|---|---|---|---|
| v10 alone | 0.6754 | 0.677 | 0.703 |
| v10 + v11 | 0.6791 | 0.684 | 0.711 |
| v10 + v13 + v11 | 0.6897 | 0.689 | 0.723 |
| + v14 (4) | 0.6953 | 0.691 | 0.722 |
| + v16 (5) | 0.6969 | 0.692 | 0.723 |
| + v15 (6) | 0.6986 | 0.691 | 0.725 |
| + v17 (7) | 0.7000 | **0.698** | **0.727** |
| + v18 (8) | 0.7015 | 0.696 | 0.727 |
| 9 models | 0.7021 | 0.693 | 0.726 |
| 10 models | 0.7037 | 0.694 | 0.727 |

Two things jump out of that table.

**Ensembling was worth about +0.024 private** (0.703 → 0.727) on top of the best single
model, and roughly half of it came from just the first two partner models. Everything after
model seven bought nothing on either leaderboard even though the offline number kept
climbing. If I ran this again I'd stop the zoo at six or seven backbones and spend the rest
of the compute somewhere else.

**The offline number stopped being informative around 0.700.** Honest cross-fit went
0.7000 → 0.7037 across the last four submissions while private sat flat at 0.726–0.727.
Past that point the combiner was fitting the 611 training documents, not learning anything
about the test set. More on this below.

---

## The five things that actually mattered

Ranked by points earned, best I can attribute them:

1. **Per-mark blending with an anchor floor** (+0.024 private). Not equal-weight averaging —
   see the failure list. For each of the 7 marks separately, search model subsets and
   weights, and always include "anchor model alone" as a candidate so the blend can never
   score worse than the best single model on OOF. Different backbones are wrong in different
   places and the rare marks benefit most: `!` went 0.408 solo → 0.432 blended, which
   nothing else we tried moved at all.
2. **Per-symbol thresholds instead of argmax** (+0.008 or so). The metric binarizes each
   symbol independently, so decode that way: 7 independent yes/no decisions with 7 exact
   1-D F1-optimal thresholds tuned on OOF, rather than one 11-way argmax where classes
   compete. This also makes multi-mark gaps like `؟!` fall out for free. Cheap and it fixed
   the comma over-firing (precision 0.595 → 0.645).
3. **Rare-window oversampling** (v3 → v4, +0.022 LB). Repeat training windows containing
   rare marks ~6× and drop the weighted cross-entropy entirely. Weighted CE and oversampling
   do the same job, and doing both distorts the calibration.
4. **TAPT + a large backbone** (v4 → v6, +0.009 LB). Continue masked-LM pretraining on the
   competition's own raw `text` (train and test, no labels involved — it's competition data,
   so it's legal) then fine-tune. Costs nothing at inference. AraBERT-large over base was
   worth roughly +0.005 of that.
5. **Adding ﷺ to the tokenizer vocabulary** (worth a lot on the dash class). This one is
   specific to religious Arabic prose: ﷺ appears 883 times in train and is almost always
   wrapped in dashes (`-ﷺ-`), making it the single strongest predictor of the `-` class.
   AraBERT's vocab doesn't contain it, so the model was blind to its best clue and mapped it
   to `[UNK]`. We added the token and resized the embedding matrix, and dash ended up one of
   our stronger classes (0.739 in the early runs, 0.787 in the final ensemble). I never ran
   the clean ablation with it removed, so treat the size as unmeasured — but the general
   lesson stands: check what your tokenizer does to domain-specific characters before you go
   looking for clever losses.

---

## What didn't work

This is the part I'd want to read first if I were picking this up cold.

**Equal-weight ensembling (v9, LB 0.614–0.628 across three tries, our worst submissions).**
Averaged three backbones with equal weights and it dragged the strong model down hard — about
0.05 below the 0.677 we already had. Weak models don't politely cancel out; they vote. Every
blend after this had "anchor alone" hardcoded as a candidate.

**Six separate attempts at the `!` and `؛` classes, all landing in the same box.** In order:
rare-window oversampling, supervised contrastive loss, focal loss, TAPT, a large backbone,
and a multi-label sigmoid head. Every one of them produced `!` F1 ≈ 0.40 and `؛` F1 ≈ 0.46.
Six independent methods hitting the identical number is not six coincidences; it's the
information ceiling of the text. Whether a sentence ends in `!` or `.` frequently depends on
the author's tone, which is not recoverable from unpunctuated words. Human annotators
disagree on these too. The published literature reports the same thing (AbjadNLP 2025 has
exclamation at F1 0.218 on similar data).

The right move, which took us too long to make, was to stop treating them as bugs and
reallocate effort to the comma at 0.698 F1 on 20,759 words — same weight in the macro
average, far more headroom, and actual textual cues to learn from.

**Pseudo-labeling with a weak teacher (v8, LB 0.672, down from 0.677).** One round of
self-training with a single 0.677 model as teacher made things worse. Retried later with the
five-model ensemble as teacher (v17) and it did help, but only by about +0.002, and a second
round (v19/v20) added nothing measurable. Verdict: not worth two days unless your teacher is
substantially stronger than the student, and even then expect single-digit thousandths.

**Supervised contrastive learning (v5).** Ranked #1 by every research pass we did, on paper
the perfect fix for low precision from tangled representations. It gave +0.006 overall and
nothing on its target classes. In hindsight the mechanism assumes the bottleneck is
*separability*, and ours was *information*. Also, per-class threshold tuning had already
banked most of the win SCL theoretically offers.

**Focal loss (v7b, LB 0.673, down from 0.677).** Clean single-variable ablation against v6.
Regressed.

**The GBDT stacker, mostly.** A gradient-boosted stack over [all model probabilities +
±2-neighbour context probabilities + 11 lexical/positional features] beat the plain weighted
blend on exactly one class out of seven (the comma), and only by a hair. I kept it because
the code gates it behind a "must beat blend by 0.002 cross-fitted" check, so it can't hurt,
but it was a lot of machinery for one class.

**Hand-written rules.** Each notebook tested a small rules layer (quotative verbs like قال
before colons, honorific handling) against its own OOF. It cleared the acceptance bar on
exactly one model out of twelve and by +0.0025. The transformer already knows these patterns.

---

## The measurement lesson, which is the real takeaway

We tracked two offline numbers all the way through:

- **full-OOF tuned** — tune thresholds on all the OOF data, score on the same data.
- **honest cross-fit** — split the training docs by parity, tune thresholds on the even
  docs, score the odd ones, and vice versa.

Early on, with two or three models, both tracked the leaderboard fine. So we trusted the
full-OOF number, and wrote that down as a finding. That was wrong. At four models it
predicted 0.6979 and the leaderboard came back 0.691. The gap grew with the size of the
search space, exactly as you'd expect: we were selecting weights and thresholds against a
611-document sample, and every extra model multiplied the number of configurations being
selected over.

Switching to the cross-fit number as the sole selection criterion, and requiring +0.002 on
*it* before spending a submission, is what kept the last week honest. It cost us some
apparent progress and it's why the final ranking (17th private vs 27th public) came out
better than the live one. Ten teams above us on the public board were, presumably, tuning
against the public score.

Worth knowing that even the honest number goes stale eventually — from seven models onward
it kept rising while both leaderboards sat still. When your validation set is 611 documents,
there's a floor on how much you can resolve, and we hit it around 0.700.

---

## Repo layout

```
notebooks/          training notebooks, one per experiment (v1 -> v22). Kaggle-ready.
combiner/
  stack_ens.py      the offline combiner: per-mark blend + GBDT stack + thresholds
  blend_ens.py      the simpler earlier version (blend only, no stacker)
  muraqqam_combiner.ipynb   the same combiner as a Kaggle notebook
docs/
  method.md         the recipe in detail — labelling, windows, TAPT, decoding, combiner
  approaches.md     every experiment v1..v22, what it tested, what happened
  lessons.md        operational gotchas (Kaggle limits, disk, GPU, notebook size)
  research-notes.md the literature sweep that drove the technique choices
  task-notes.md     Arabic punctuation domain notes and metric quirks
results/            score tables as CSV
```

Not included: the competition data (redistribution isn't allowed — get it from Kaggle), the
trained checkpoints, and the ~530 MB of `.npy` probability artifacts. The notebooks
regenerate the artifacts; the combiner needs nothing else.

## Running it

Training, on Kaggle with the competition attached and a T4 selected:

```
open any notebooks/muraqqam_v*.ipynb -> Run All
```

Each notebook writes `oof_symprob_vNN.npy`, `test_symprob_vNN.npy`, `gold_symmh_vNN.npy`,
the doc offsets and the test ids into the kernel output. Pull those into `artifacts_ens/`
and combine:

```bash
python combiner/stack_ens.py v10 v15 v13 v14 v11 v16 v17    # first tag = anchor
```

It prints the per-mark honest comparison, the macro estimate, and writes the submission CSV.
Takes about two minutes on a laptop for ten models.

The one hard rule if you extend the zoo: **never change the fold split.** All the artifacts
have to come from `random_state=42` or the OOF rows don't line up and every comparison
becomes meaningless. Vary the training seed instead (that's what v15 is).

---

## Would I do it differently

Given the same two weeks:

- Stop the model zoo at six backbones. Models seven through twelve cost several days of
  quota and returned nothing on the private board.
- Spend that time on the comma and the period instead, which is where the actual headroom
  was and which we identified correctly but never acted on properly.
- Move to the honest cross-fit number from day one rather than day nine.
- Test document-level (book-level) validation splits early. The source data is a collection
  of proofread books and punctuation style is personal to an author, so random 5-fold across
  documents probably leaks style. The KSAA paper warns about exactly this and we never got
  around to checking it.

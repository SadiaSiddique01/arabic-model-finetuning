# The method, in detail

Everything a training notebook does, in order, and then what the offline combiner does with
the output. All 22 notebooks in `notebooks/` share this template; only the config cell
changes between them.

---

## 1. Turning the text into labels

`train.csv` gives you both versions of every document: `text` (stripped) and `final_text`
(the original, punctuated). Walk `final_text` word by word and record what sits in the gap
after each word.

```
final_text:   أكل الولد، ثم نام.

  أكل    -> 0     (nothing)
  الولد  -> ،
  ثم     -> 0
  نام    -> .
```

The label set is 11 classes, not 8:

```python
LABELS = ["0", ".", "،", "؟", "!", ":", "؛", "-", "؟!", "!-", "-:"]
```

The last three are the multi-mark gaps that actually occur in the data (`؟!` 229 times,
`!-` 80, `-:` 77). The metric scores each symbol independently, so a `؟!` gap earns credit
on both the `؟` exam and the `!` exam. Treating them as their own classes means the model
can predict them; collapsing them to a single mark throws away free points. When the
per-symbol probability matrix is built at the end, a `؟!` prediction contributes to both
columns.

Label goes on the **first subword** of each word; every other subword gets `-100` (ignored
by the loss).

### Text normalisation, carefully

Two things happen to the input, and only to the input:

- **Diacritics stripped.** Arabic tashkeel (fatha, damma, sukun, shadda and friends) appear
  inconsistently in this corpus. AraBERT was pretrained on undiacritised text, so a
  diacritised word tokenises into garbage. Strip them for the model.
- **ﷺ and • added to the tokenizer vocabulary.** `EXTRA_TOKENS = ["ﷺ", "•"]`, then
  `resize_token_embeddings`. ﷺ (U+FDFA, "peace be upon him") occurs 883 times in train and is
  nearly always bracketed by dashes. Without this it's `[UNK]` and the model can't see the
  strongest cue it has for the `-` class.

The rebuilt output text always uses the **original untouched words**. The submission
validator requires every non-punctuation character to survive unchanged, so normalisation is
strictly a model-input-side operation. `normalize_word` also refuses to return an empty
string, so a word made entirely of stripped characters can't vanish and break alignment.

Do not normalise the Arabic punctuation code points to their Latin lookalikes. `،` is
U+060C, `؛` is U+061B, `؟` is U+061F, and the metric compares code points.

---

## 2. Windows

Documents run to 6,000+ words; the encoder takes 512 subword tokens. So:

- Training windows: 256 words, stride 128 (50% overlap), truncated to 512 tokens.
- Inference windows: same 256 words, stride **64** — four overlapping views of every word.

At inference the probabilities from all windows covering a word are averaged, with a linear
**edge down-weight**: predictions for words within 32 positions of a window boundary count
for less, because a word at the edge of a window has context on only one side. This is the
dense edge-weighted decoding from arXiv 2112.08098 and it's free (inference only). Worth
about +1.9 F1 in the paper; we didn't ablate it separately.

---

## 3. Class imbalance: oversample, don't reweight

85% of gaps have no punctuation. The rare classes (`؟`, `!`, `؛`, and the three multi-mark
ones — everything under ~1% of positions) get handled by repeating their windows:

```python
def repeat_factor(labels):
    """1 + ceil(sqrt(sum of rarity over rare-mark tokens in the window)), capped at 8."""
```

where rarity of class c is `-log2(count(c) / total)`. A window containing several rare marks
gets repeated more. In practice this expands the training set about 6×.

Crucially the loss is then **plain cross-entropy**. v3 used inverse-sqrt-frequency weighted
CE; v4 dropped it in favour of oversampling and gained +0.022 LB. Doing both double-counts
the correction and wrecks the calibration, which matters because the whole decode stage
depends on well-behaved probabilities.

---

## 4. TAPT

Before fine-tuning, run masked-language-modelling on the competition's own raw text — the
`text` column of both train and test, unpunctuated, no labels involved. 3 epochs, 15% mask
rate, tokens packed into full 512-length blocks so long documents don't get truncated away.
Then fine-tune the adapted checkpoint.

This is legal under "competition data only" (it's the competition's data) and costs nothing
at inference. It was worth roughly +0.004 on its own.

One caveat we tracked: the model sees the raw text of the validation folds during TAPT. It
never sees their labels, but the vocabulary exposure could inflate CV. It didn't — v6's CV
came in *below* its LB — so we stopped worrying about it.

AraELECTRA has no MLM head, so `DO_TAPT = False` for v16/v22. Don't waste an hour finding
this out the way we did.

---

## 5. Fine-tuning

5 folds, `KFold(n_splits=5, shuffle=True, random_state=42)`, and that split is frozen
forever across every notebook in the zoo. Vary the *training* seed for diversity (v15 is
v10 with seed 43), never the fold split.

Per-backbone settings that actually mattered:

| backbone | batch | grad accum | lr | epochs | notes |
|---|---|---|---|---|---|
| bert-large-arabertv02 | 8 | 2 | 2e-5 | 4 | gradient checkpointing on |
| bert-base-arabertv02 | 16 | 1 | 3e-5 | 7 | no checkpointing needed |
| xlm-roberta-large | 4 | 4 | 1.5e-5 | 4 | fp16-fragile, `save_only_model=True` |
| CAMeLBERT-mix, ARBERTv2, AraELECTRA | 16 | 1 | 3e-5 | 7 | base-size defaults |

fp16 throughout. `CUDA_VISIBLE_DEVICES=0` set before importing torch — Kaggle's 2×T4
DataParallel silently breaks gradient checkpointing, which the large models need.

Each fold produces out-of-fold predictions for its held-out documents, so after five folds
every training word has a prediction from a model that never saw it.

---

## 6. Decoding: per-symbol thresholds

This is where the metric shape gets exploited. The metric binarises each of the 7 symbols
independently, so decode independently too.

Convert the 11-class softmax into a 7-column per-symbol probability matrix (the multi-mark
classes contribute to both of their columns). Then for each symbol, find the threshold that
maximises F1 exactly — sort by score, take cumulative TP/FP/FN, read off the argmax:

```python
def best_thr(scores, y):
    order = np.argsort(-scores); ys = y[order]; ss = scores[order]
    tp = np.cumsum(ys); fp = np.cumsum(1-ys); fn = ys.sum()-tp
    f1 = 2*tp/np.maximum(2*tp+fp+fn, 1); k = int(np.argmax(f1))
    ...
```

No grid search, no coordinate ascent — it's a 1-D problem with a closed-form answer.

Two reasons this beats argmax over 11 classes. First, argmax makes the classes compete when
the metric doesn't: a rare mark loses to "no punctuation" at 0.4 confidence even though
predicting it would be F1-positive. Second, multi-mark gaps emerge naturally, since two
symbols can both clear their thresholds.

Worth about +0.008, and it fixed the comma over-firing that a whole earlier version was
built around.

---

## 7. What each notebook saves

The point of the whole exercise:

| file | shape | what it is |
|---|---|---|
| `oof_symprob_vNN.npy` | 233334 × 7 | per-word, per-symbol OOF probabilities on train |
| `test_symprob_vNN.npy` | 59211 × 7 | same on test |
| `gold_symmh_vNN.npy` | 233334 × 7 | the gold multi-hot labels (identical across runs — the combiner asserts this) |
| `oof_doc_offsets_vNN.npy` | 612 | document boundaries into the OOF array |
| `test_doc_offsets_vNN.npy` | 212 | same for test |
| `test_ids_vNN.npy` | 211 | test row ids in artifact order |
| `taus_vNN.npy` | 7 | that model's own thresholds (not used by the combiner, useful for debugging) |

Six megabytes per model. That's the entire interface between the GPU layer and the
combining layer.

---

## 8. The combiner (`combiner/stack_ens.py`)

Runs on CPU in about two minutes for ten models. Three stages, all selected by an honest
cross-fitted score: split the 611 documents by index parity, fit on even and evaluate on
odd, then swap, and average the two F1s.

**Stage 1, per-mark greedy blend.** For each of the 7 marks independently, search a candidate
set of weight vectors over the models: every non-empty subset at equal weights, plus an
anchor-heavy grid (anchor at 0.5/0.6/0.7/0.8/0.9, rest split evenly). "Anchor alone" is
always in the candidate set, which is the guardrail — the blend mathematically cannot score
below the best single model on OOF. Pick the candidate with the best cross-fitted F1.

Different marks pick genuinely different mixes. The colon leans hard on one or two models;
the comma wants everything.

There's a `COARSE=1` environment variable that shrinks the candidate set to
equal-weight-of-top-k plus a two-point anchor grid, about ten candidates instead of 2^M.
Built as an anti-overfit measure at seven models. It scored *worse* on both leaderboards
(0.690/0.723 vs 0.698/0.727 for the full search), so the selection overfitting we were
worried about wasn't coming from the weight grid.

**Stage 2, per-mark GBDT stacker.** A `HistGradientBoostingClassifier` per mark, over:

- every model's 7 probabilities (so 7M features)
- their mean
- the mean probabilities of the words at offsets −2, −1, +1, +2 (context — a period two
  words ago changes what's likely here)
- 11 lexical/positional features: word length, contains-digit, next-word-is-honorific,
  word-is-a-quotative-verb (قال/يقول/أجاب...), next-word-opens-a-quote, is-last-word,
  is-first-word, relative position in doc, distance since the last predicted terminal mark,
  log doc length, distance to doc end.

The stack is only used for a mark if it beats the blend by **more than 0.002 cross-fitted**,
because it has far more capacity to overfit. In practice it won on the comma and nothing
else, in every configuration we ran.

**Stage 3, thresholds and output.** Re-tune the 7 exact thresholds on the final blended OOF,
apply to the blended test probabilities, and rebuild the text. Marks within a gap are
emitted in a canonical order (`؟!-:؛،.`) and the output is checked word-for-word against the
input before writing.

The script also dumps `teacher_*.npy` — the blended test probabilities and thresholds — which
is what the pseudo-labelling notebooks consume.

---

## 9. Pseudo-labelling (v17, v19–v22)

Take the current best ensemble's blended test probabilities. For each test word and each
symbol, keep the label only where the ensemble is decided: probability ≥ 0.90 (mark present)
or ≤ 0.10 (mark absent). Everything ambiguous is masked with `-100` so it produces no
gradient. At 0.90 that kept 80.3% of test words.

The resulting pseudo-documents are appended to every fold's *training* split (never to the
validation split — the OOF has to stay honest) and the model is retrained from scratch.

Results: with a single 0.677 model as teacher (v8) this **regressed** to 0.672. With the
five-model 0.692 ensemble as teacher (v17) it was worth about +0.002. A second round with
a stronger teacher still (v19, v20) added nothing measurable. The teacher has to be clearly
better than the student, and even then the returns here were small.

# Every experiment, in order

Twenty-two numbered runs over two weeks. This is the complete log including the ones that
went backwards, since those are the ones that cost time. LB numbers are public leaderboard
unless stated.

Two offline numbers appear throughout:

- **full-OOF** — thresholds tuned on all out-of-fold predictions, scored on the same data.
  Optimistic.
- **cross-fit** — training documents split by parity, thresholds tuned on one half and
  scored on the other, both ways, averaged. This is the honest one.

---

## Phase 1 — getting an honest baseline (v1–v3)

### v1 — three backbones, one split
`notebooks/muraqqam_v1.ipynb`

AraBERTv02 + CAMeLBERT-mix + AraELECTRA, trained once each on a 90/10 document split,
probabilities averaged. Weighted cross-entropy ∝ 1/√frequency. Per-class logit bias tuning
on the validation split. Overlapping 256-word windows with probability averaging.

Validation 0.6512 → **LB 0.633**. The 62-document validation set was optimistic by 0.018,
which was the first useful thing we learned.

### v2 — 5-fold, for the honesty
`notebooks/muraqqam_v2_kfold.ipynb`

Same recipe, single backbone, 5-fold cross-validation so every training document gets a
prediction from a model that never saw it.

OOF 0.6436 → **LB 0.634**. Barely moved the score, which was the point: the estimate now
matched reality to within 0.001. From here we could test ideas offline instead of gambling
submissions against a daily limit.

v2's other output was the per-mark report card that set the whole agenda:
`:` 0.830 · `؟` 0.757 · `-` 0.739 · `.` 0.706 · `،` 0.652 (precision only 0.55) ·
`؛` 0.430 · `!` 0.391.

### v3 — the ensemble, properly
`notebooks/muraqqam_v3_3backbones.ipynb`

Three backbones × 5 folds, 7 epochs, and a wider logit-bias grid after noticing several v2
biases had saturated at the edge of the old one.

OOF 0.6604 → **LB 0.646**. Confirmed the ensemble was real: +0.017 CV and +0.012 LB over
single-backbone v2, even though CAMeLBERT and AraELECTRA are individually weaker. Diversity
cancelled errors and the weak models didn't drag. (This turned out to be true only because
we were averaging *within* a well-matched trio — see v9.)

---

## Phase 2 — attacking the rare classes (v4–v8)

At this point the bottleneck was clear: `!` at 0.399 and `؛` at 0.470, plus comma precision
at 0.595. We ran a four-way literature sweep (summarised in `research-notes.md`) and picked
three techniques for v4.

### v4 — oversampling + per-symbol thresholds + dense decoding
`notebooks/muraqqam_v4_rareclass.ipynb`

Three changes at once, all evidence-backed:
1. Rare-window oversampling (~6.2×) with plain CE, dropping the weighted CE.
2. Per-symbol exact F1-optimal thresholds instead of one 11-way argmax.
3. Dense overlap at inference (stride 64, four views per word) with edge down-weighting.

cross-fit 0.6707 / full-OOF 0.6726 → **LB 0.668**. Biggest single jump of the whole
competition (+0.022). Improved 6 of 7 marks. Comma precision 0.595 → 0.645.

New bottleneck after v4: `!` and `؛` were now over-firing (precision 0.36 / 0.42), and
oversampling was exhausted — more of it bought recall at the cost of precision.

### v5 — supervised contrastive learning
`notebooks/muraqqam_v5_scl.ipynb`

Token-level SCL as an auxiliary loss (λ=0.1, τ=0.1), sampling all rare-mark tokens plus
~2000 no-mark tokens per step. The idea: pull same-mark token embeddings together and push
different-mark ones apart, so the decision boundary for `!` gets cleaner.

**LB 0.674.** Overall gain, target classes untouched: `!` 0.401, `؛` 0.456 — both slightly
*below* v4. The mechanism assumes the bottleneck is separability. Ours wasn't.

### v6 — TAPT + a large backbone
`notebooks/muraqqam_v6_tapt_large.ipynb`

Masked-LM warm-up on the competition's own raw text, then fine-tune
`bert-large-arabertv02` over 5 folds.

**LB 0.677.** Best single model of the competition and the recipe every later zoo notebook
inherited. Same story on the target classes though: `!` 0.404, `؛` 0.461.

Useful side observation: v5 and v6 both finished in under 2.1 h of a 12 h session and used
0.5 min of the 20 min inference budget. We had far more compute headroom than we were using,
which is what made the model zoo possible later.

### v7a — scale up (crashed)
`notebooks/muraqqam_v7a_scale.ipynb`

v6's recipe at 5 folds × 3 TAPT'd backbones. Died on disk exhaustion: HF Trainer's
per-epoch checkpoints carry full optimiser state, and 15 large-model checkpoints don't fit
in a Kaggle session. Fix is `save_only_model=True`. Cost us a run.

### v7b — focal loss
`notebooks/muraqqam_v7b_focal.ipynb`

Clean single-variable ablation of v6: identical everything, loss swapped from CE to focal
(γ=2, mild sqrt-inverse-frequency weights). The last honest swing at the rare marks.

**LB 0.673**, down from 0.677. Rare classes unmoved.

That made four independent methods landing on `!` ≈ 0.40 / `؛` ≈ 0.46 — oversampling, SCL,
large+TAPT, focal — plus a fifth from a different pipeline in the team that used a
multi-label sigmoid head and got 0.398 / 0.470. Five methods, one number. We stopped
treating those two classes as fixable.

### v8 — pseudo-labelling, round one
`notebooks/muraqqam_v8_pseudolabel.ipynb`

Self-training: take v6's test predictions, keep the confident ones (≥0.90), mask the rest
with `-100`, append them to each fold's training split, retrain.

**LB 0.672**, down from 0.677. The teacher was a single 0.677 model — not good enough to
teach itself anything. Retested much later with a real ensemble teacher (v17).

---

## Phase 3 — the pivot (v9)

### v9 — equal-weight blending, and the worst score of the run
`notebooks/muraqqam_v9_sigmoid_rules.ipynb`

A port of a second pipeline we had in the team: multi-label sigmoid head, a hand-written
rules layer, and an equal-weight mean blend across three backbones.

**LB 0.614, then 0.628 on two retries** — against 0.677 already in hand. A regression of
~0.05, and by a distance the worst submissions of the run.

The diagnosis mattered more than the loss. The sigmoid head was fine and the rules were
neutral; the damage was the **equal-weight mean**. Averaging a 0.677 model with two ~0.63
models at equal weight pulls the good one down. v3's ensemble had worked because its three
members were closely matched — that was luck, not a principle, and we'd generalised it
wrongly.

The rule that came out of this and never changed again: **never average models with equal
weights. Select per class, with the strongest model as a floor.** That constraint is what
the entire second half of the competition is built on.

---

## Phase 4 — the model zoo + offline combiner (v10–v22)

The architecture flipped here. Instead of one notebook that trains everything and submits,
each notebook trains **one** backbone and saves per-word probabilities; a separate CPU script
combines them offline. Same fold split in every notebook (`random_state=42`), forever.

Why this was the right call:

- Combining became a two-minute laptop experiment instead of a five-hour GPU run.
- Runs became independent, so a teammate could produce an artifact on their own quota.
- When our GPU quota ran out on day nine, the score kept improving anyway.

### The zoo

| tag | notebook | backbone | what it was for | cross-fit |
|---|---|---|---|---|
| v10 | `muraqqam_v10_anchor.ipynb` | bert-large-arabertv02 | the anchor, v6's recipe | 0.6754 |
| v11 | `muraqqam_v11_camel.ipynb` | CAMeLBERT-mix | classical Arabic coverage | 0.6278 |
| v13 | `muraqqam_v13_base.ipynb` | bert-base-arabertv02 | cheap, strong, different size | 0.6660 |
| v14 | `muraqqam_v14_xlmr.ipynb` | xlm-roberta-large | different tokenizer family, reads diacritics | 0.6641 |
| v15 | `muraqqam_v15_large_s43.ipynb` | large-arabertv02, seed 43 | seed diversity on the best backbone | 0.6728 |
| v16 | `muraqqam_v16_electra.ipynb` | araelectra-base-discriminator | different pretraining objective | 0.6334 |
| v17 | `muraqqam_v17_pseudolabel.ipynb` | large + pseudo-labels | ensemble teacher, round 1 | 0.6720 |
| v18 | `muraqqam_v18_arbert.ipynb` | ARBERTv2 | different pretraining corpus | 0.6609 |
| v19 | `muraqqam_v19_pseudo_r2.ipynb` | large + pseudo r2 | stronger teacher | 0.6729 |
| v20 | `muraqqam_v20_xlmr_pseudo_r2.ipynb` | xlm-r-large + pseudo r2 | | 0.6637 |
| v21 | `muraqqam_v21_pseudo.ipynb` | base-arabertv02 + pseudo | | 0.6661 |
| v22 | `muraqqam_v22_pseudo.ipynb` | araelectra + pseudo | | 0.6329 |

(There is no v12 — that tag was used for a blend submission, not a model.)

### What the combiner did to those numbers

| stack | cross-fit | public | private |
|---|---|---|---|
| v10 alone | 0.6754 | 0.677 | 0.703 |
| v10+v11 | 0.6791 | 0.684 | 0.711 |
| v10+v13+v11 | 0.6897 | 0.689 | 0.723 |
| +v14 | 0.6953 | 0.691 | 0.722 |
| +v16 | 0.6969 | 0.692 | 0.723 |
| +v15 | 0.6986 | 0.691 | 0.725 |
| +v17 | 0.7000 | 0.698 | 0.727 |
| +v18 | 0.7015 | 0.696 | 0.727 |
| 9 models | 0.7021 | 0.693 | 0.726 |
| 10 models | 0.7037 | 0.694 | 0.727 |

Diminishing returns are brutal after model four and total after model seven. The first
partner model was worth +0.008 on the private board; models eight through ten were worth
zero, collectively, across about four days of quota.

### Late experiments inside the combiner

- **`COARSE=1` candidate set** (equal-weight-of-top-k plus a two-point anchor grid, ~10
  candidates instead of 2^M). Built to reduce selection overfitting at seven models. It made
  things worse — 0.690/0.723 against 0.698/0.727 for the full search. The overfitting we
  were chasing wasn't in the weight grid.
- **Seven-model subset swaps** (v14→v20, v13→v21, v17→v19). All within 0.0004 cross-fit of
  each other; public 0.693–0.696, private 0.719–0.725. At that point the differences were
  noise and we were choosing between coin flips.

---

## Final standing

Private **0.727, 17th of 126**. Public **0.698, 27th**. Best single model on the private
board was 0.703, so the combining layer was worth about +0.024.

The ten-place gap between public and private rank is the part I'd point at. We selected
every submission on a cross-fitted offline number and refused to chase the public board.
Some of the teams that finished above us on public didn't hold their position.

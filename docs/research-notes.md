# Literature sweep, and how it held up

Before committing GPU time we ran a survey across four adjacent literatures: English/ASR
punctuation restoration, Chinese and Japanese punctuation (including classical Chinese),
small-data and class-imbalance methods, and recent Arabic NLP. What follows is the shortlist
we came out with, annotated afterwards with what actually happened when we ran it.

The short version: the techniques with the strongest published evidence for our exact
bottleneck were the ones that did nothing for us, and the boring infrastructure decisions
(ensembling properly, thresholding properly) carried the result. That's not an argument
against reading the literature — it's an argument for treating every paper result as a
hypothesis about *your* data.

---

## What the survey ranked highest, and what happened

| technique | why it was picked | what happened |
|---|---|---|
| Token-level supervised contrastive loss | ranked #1 independently by all four passes; clearest published rare-class evidence (+1.9–3.2 F1) | tried in v5. +0.006 overall, **nothing on the target classes**. Mechanism assumes the bottleneck is separability; ours was information. |
| Rare-window oversampling with plain CE | NAACL 2022 sCR: +4.9–6.9 macro on corpora our size | tried in v4. **Best single change of the competition**, +0.022 LB. |
| Per-symbol threshold decision layer | exact 1-D F1 optima in metric space | tried in v4. Worth ~+0.008 and fixed comma over-firing. Kept forever. |
| Dense overlapping decoding with edge down-weighting | arXiv 2112.08098, +1.9 F1, inference-only | in v4 onward. Never ablated separately, no reason to remove it. |
| TAPT on in-domain text | ACL 2020, +2–4 F1 at our corpus size | v6. Worth ~+0.004. Legal here because the corpus is the competition's own text. |
| Focal loss | standard rare-class lever, the one thing the other four attempts hadn't used | v7b. **Regressed** 0.677 → 0.673. |
| Test-set pseudo-labelling | Interspeech 2021, +1.6–2.2 on punctuation | v8 regressed with a weak teacher; v17 gained ~+0.002 with an ensemble teacher. |
| Larger backbones (AraBERT-large, XLM-R-large) | published Arabic punctuation SOTA ≈ 0.70 suggests base models cap out below the leaders | large-arabertv02 became the anchor. Worth ~+0.005 over base. |

Never got to, in rough order of how much I'd want to try them next: scalar-mix over all
encoder layers (reported +6.2 F1 on cue-poor positions, cheap), Dice / soft-macro-F1 loss
blended with CE (beat focal on every NER set tested), R-Drop, Mixout, and model soups.

## Explicitly rejected, with reasons

- **CRF decoding head.** Two of the four passes initially flagged it as promising for comma
  consistency. A third found the verified result: under full fine-tuning the gain vanishes
  while costing 4.6–7.7× per epoch, and it breaks probability-averaging over overlapping
  windows because a CRF emits a path, not per-token probabilities. Skipped.
- **Post-hoc logit adjustment.** Mathematically the same thing as per-class threshold
  tuning, which we already do exactly rather than approximately. Stacking them
  double-counts. Only the *train-time* variant (balanced softmax) would have added anything.
- **Vanilla label smoothing.** Uniform smoothing is known to hurt minority classes, which is
  the opposite of what we needed.
- **Any external corpus.** The rules banned external data, so Tashkeela and every
  domain-pretrained classical-Arabic checkpoint were out. Using the *test set's own raw
  text* for TAPT and pseudo-labelling is not external data and is standard practice.
- **Generative LLMs.** Ruled out three ways: rules ban closed models, the 20-minute
  inference budget, and — the practical one — a generative model can silently alter a word,
  which gets the whole submission rejected by the format validator.

---

## The most useful thing the survey turned up

Classical-Chinese punctuation restoration (断句/标点) is a near-exact structural mirror of
this task: unpunctuated historical text, a ~7-mark inventory, per-token labelling, per-mark
F1, and the same rare-mark bottleneck. The EvaHan2024 shared task reports two numbers worth
internalising:

- Boundary F1 ≈ 88% but punctuation F1 ≈ 75%. **Knowing that a break exists is much easier
  than knowing which mark goes there.** That matches our per-class table exactly.
- Roughly 10% performance drop on unseen genres.

That second point is the one I'd act on first next time. Our data is 611 documents drawn
from proofread books, and punctuation style is personal to an author and an editor. Random
5-fold across documents almost certainly leaks style between folds. A book-level or
genre-level split would give a more pessimistic and more trustworthy number. The KSAA
punctuation paper warns about the same domain shift. We identified this on day two and never
tested it, which is my main regret about the run.

---

## Reference points for calibration

- AbjadNLP 2025, "Evaluation of LLMs on Arabic Punctuation Prediction" — fine-tuned
  AraBERTv02 per-class F1 on 25 KSAA proofread books: comma 85.1, colon 89.8, question 84.8,
  period 67.5, semicolon 58.7, exclamation 21.8. Macro ≈ 0.68. Likely the same data family
  as this competition. https://aclanthology.org/2025.abjadnlp-1.15.pdf
- Published Arabic punctuation restoration SOTA sits around 0.70 macro. The eventual winner
  here reached 0.744 private, so the ceiling was softer than the literature suggested — but
  knowing the anchor kept expectations sane while we were at 0.63.

## Papers the choices came from

- Token-level SCL — https://arxiv.org/abs/2107.09099
- Overlapped-window decoding — https://arxiv.org/pdf/2112.08098
- Dice loss — https://arxiv.org/abs/1911.02855
- Threshold moving for macro-F1 — https://arxiv.org/pdf/1402.1892
- CRF non-gain under full fine-tuning — https://arxiv.org/abs/2101.07343
- R-Drop — https://arxiv.org/abs/2106.14448 · Mixout — https://arxiv.org/abs/1909.11299
- Small-data fine-tuning stability — https://arxiv.org/abs/2006.04884
- Model soups — https://arxiv.org/abs/2203.05482 · SWA — https://arxiv.org/abs/1803.05407
- SeqMix — https://arxiv.org/abs/2010.02322
- Logit adjustment — https://arxiv.org/abs/2007.07314 · balanced softmax — https://arxiv.org/abs/2007.10740
- Arabic encoder benchmarks (ORCA) — https://aclanthology.org/2023.findings-acl.609.pdf
- EvaHan2024 classical Chinese — https://aclanthology.org/2024.lt4hala-1.27/
- SEPP-NLG 2021 winning system — http://ceur-ws.org/Vol-2957/sepp_paper3.pdf

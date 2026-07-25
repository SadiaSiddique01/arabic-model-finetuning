# Things that cost us time

Practical stuff, mostly learned the expensive way. Split into modelling and operations.

---

## Modelling

**Never average models with equal weights.** Cost us about 0.05 when the members weren't
matched (see v9 in `approaches.md`). Blend per class, and always include "best single model alone" as a
candidate so the search has a floor it can't fall below.

**Pick the honest validation number early and never look at the other one.** We tracked both
a full-OOF number and a cross-fitted one. With 2–3 models they agreed, so we wrote down
"full-OOF predicts the LB" as a finding. At 4 models it predicted 0.6979 and the LB returned
0.691. The gap grows with the size of the configuration space you're selecting over, which
is obvious in hindsight. Requiring +0.002 *cross-fitted* before spending a submission is
what kept the last week from drifting.

**Even the honest number has a resolution limit.** From seven models on it kept rising
(0.700 → 0.7037) while both leaderboards sat flat. 611 documents can only resolve so much.
When your offline metric moves and the leaderboard doesn't, twice in a row, stop optimising
that metric.

**When several unrelated methods hit the same number, it's a ceiling, not a coincidence.**
Six approaches to the `!` and `؛` classes all landed at F1 ≈ 0.40 / 0.46: oversampling,
supervised contrastive loss, focal loss, TAPT, a bigger backbone, and a multi-label sigmoid
head. We should have called it after three and moved the effort to the comma, which had
20,000 examples, real textual cues, and the same weight in the macro average.

**Match the decode to the metric.** If the metric scores each class independently, don't
decode with an argmax that makes classes compete. Seven independent thresholds, each solved
exactly, was worth about +0.008 and took an afternoon.

**Oversampling and weighted loss do the same job.** Doing both distorts the probabilities,
which matters when a later stage depends on them being calibrated. Pick one — the evidence
at this data size favours oversampling with plain cross-entropy.

**Check your tokenizer against the domain before reaching for clever losses.** The single
highest-value data discovery here was that ﷺ, the strongest predictor of one whole class,
was mapping to `[UNK]`. Two lines to fix.

**Pseudo-labelling needs a teacher that's actually better than the student.** With a single
model as teacher it regressed. With a 5-model ensemble it gained +0.002. A second round
gained nothing.

---

## Kaggle operations

**Quota, and how it ends.** 30 GPU-hours a week, 2 concurrent GPU kernels, 12 hours per
session. There's no warning when you're close and no CLI command to stop a running kernel
(web UI only). Ours ran out on day nine of fourteen with a run auto-cancelled 45 seconds in.
Design so that a dead quota isn't fatal — that's a large part of why the artifact-zoo split
was worth it.

**`save_only_model=True` on anything large.** HF Trainer's per-epoch checkpoints include
full optimiser state, about 4.5 GB per checkpoint for xlm-roberta-large. Fifteen of those
fill the disk and kill the session. This killed two runs before we noticed.

**One GPU, set before importing torch.**

```python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch  # after, not before
```

Kaggle's 2×T4 option wraps the model in DataParallel, which silently breaks gradient
checkpointing, which the large models need to fit in memory. You get an OOM that looks like
a batch-size problem and isn't.

**Pin the accelerator to T4 in kernel metadata** (`"machine_shape": "NvidiaTeslaT4"`). The
P100 you sometimes get instead didn't have working kernels for our torch build.

**Add a GPU smoke test at the top of the notebook.** One tiny matmul on cuda, wrapped in a
try/except with a message that says "this is an environment mismatch, not your code". Fails
in 40 seconds instead of two hours.

```python
_ = (torch.randn(64, device="cuda") @ torch.randn(64, device="cuda")).sum().item()
```

**Strip `metadata.widgets` before pushing a notebook via the API.** tqdm progress bars get
serialised into the notebook JSON and blow past the 1 MB source limit. The push fails with
an unhelpful error.

**Time your own inference and guard it.** The rule was under 20 minutes; we printed the
measured time every run with an 18-minute assertion. Our final ensemble used about 4. Knowing
you have 16 minutes of unused budget changes what you're willing to try.

**Self-check the submission before writing it.** This competition rejected any row where the
non-punctuation words didn't match the input exactly. Every notebook re-tokenises its own
output and asserts word-for-word equality against the source. Cheap insurance against
burning a submission slot on a formatting bug.

---

## Arabic-specific traps

**`arabertv02` and `arabertv2` are different models.** The one without the `0` needs Farasa
segmentation as a preprocessing step, which would have broken word alignment. The naming is
genuinely awful.

**Use the Arabic code points.** `،` U+060C, `؛` U+061B, `؟` U+061F. Do not let any
normalisation step map them onto `,` `;` `?` — the metric compares code points and you'll
score zero on three classes while your local evaluation looks fine.

**Strip diacritics from the model input, keep them in the output.** The encoders were
pretrained on undiacritised text. But the validator wants every original character back, so
normalisation has to be input-only, and the reconstruction has to use the untouched words.

**Guard against words disappearing.** A word made entirely of diacritics normalises to the
empty string, which shifts every subsequent alignment by one. Return the original word if
normalisation empties it.

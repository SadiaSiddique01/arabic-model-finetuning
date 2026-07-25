# The task, the metric, and the Arabic

Notes on what the seven marks actually do in this corpus, and the exploitable details of how
the competition scored things. Written partly for teammates who don't read Arabic.

---

## The metric, precisely

Macro-F1 over 7 classes: `.` `،` `؟` `!` `:` `؛` `-`. The "no punctuation" class is excluded
from the average, so a submission that adds nothing scores exactly 0.0 rather than 0.85.

Mechanically: at every word position, each of the seven symbols is binarised independently
and scored with its own F1, then the seven F1s are plain-averaged. Three consequences worth
building around:

1. **Rare classes are worth as much as common ones.** 850 question marks and 20,741 commas
   contribute equally to the final number. Every hour of engineering should go to whichever
   class has the most headroom per unit effort — which is *not* automatically the worst
   class, as we found out the hard way.
2. **Multiple marks per gap are legal and separately scored.** `؟!` occurs 229 times in
   train, `!-` 80, `-:` 77. A pipeline that forces one mark per gap silently gives up credit
   on both exams. We made them their own label classes.
3. **Anything that isn't one of the seven must be reproduced exactly.** Parentheses, quotes,
   numbers, the honorific ﷺ — not scored, but the evaluator uses them to align your output
   with the reference, and any row where the non-punctuation content doesn't match gets the
   submission rejected outright.

Point 3 is why every notebook re-tokenises its own output and asserts word-for-word equality
before writing the CSV, and why the normalisation applied to the model's input is never
applied to the reconstructed text.

## Class distribution in train

| mark | count | what it is |
|---|---|---|
| `،` | 20,741 | Arabic comma |
| `.` | 8,942 | period |
| `:` | 3,121 | colon |
| `-` | 2,292 | dash |
| `؛` | 2,233 | Arabic semicolon |
| `!` | 882 | exclamation |
| `؟` | 850 | Arabic question mark |
| `؟!` | 229 | both |
| `!-` | 80 | both |
| `-:` | 77 | both |

About 85% of word positions carry no mark at all.

---

## What each mark does here, and how hard it was

The corpus is religious and classical prose — hadith, prophetic biography, that register.
That shapes every one of these. F1 figures below are honest cross-fitted numbers from the
four-model ensemble; the later stacks moved them by a few thousandths at most.

**`:` colon — our best class (F1 0.873).** Highly structural. It
follows quotative verbs (قال, يقول, أجاب — "he said", "he says", "he replied") before a
quotation, and precedes lists. Very learnable, and the pattern is stable across authors.

**`؟` question mark (0.818).** Arabic questions are strongly signalled by opening particles:
هل, ماذا, لماذا, كيف, أين ("did/what/why/how/where"). The model picks these up quickly.

**`-` dash (0.787).** In this register the dash brackets honorifics: `-ﷺ-` after the
Prophet's name, `-رضي الله عنه-` ("may God be pleased with him") after a companion's. Highly
structural — *provided the model can see the honorific*. ﷺ is a single Unicode character
(U+FDFA) that AraBERT's vocabulary doesn't contain, so out of the box it becomes `[UNK]` and
the strongest cue for this class is invisible. Adding it to the tokenizer is two lines and it
is the highest-leverage data observation in this whole project.

**`.` period (0.753).** Decent but not great, and this is where real headroom sat. Knowing
that a sentence *ends* is much easier than knowing it ends with a period rather than an
exclamation — the same split the classical-Chinese literature reports (boundary F1 88% vs
mark F1 75%).

**`،` comma (0.717).** The interesting one. Arabic prose in this register uses commas far
more densely than English does; authors chain clauses with و ("and") plus a comma. It's 9%
of all gaps. Early models over-fired badly (precision 0.55) because comma is the default
guess whenever a break is likely. Per-symbol thresholding fixed most of that. At 0.717 on
20,759 examples with genuine syntactic cues, this was the class with the most available
points, and identifying that correctly but not acting on it is the main strategic mistake in
this run.

**`؛` semicolon (0.485).** Marks a pause stronger than a comma, often before a clause giving
a reason. Human editors disagree about comma-versus-semicolon here, and the literature
confirms the class is partly subjective. Six different methods all put it at ~0.46 solo.

**`!` exclamation (0.432).** The hardest. Whether a sentence ends `!` or `.` frequently
depends on the author's intonation, which the unpunctuated words simply do not carry. The
AbjadNLP paper reports F1 0.218 for exclamation on comparable data; we got 0.43 out of the
ensemble, which is well above that and still the floor of our score.

Notable: `!` was the one class that responded to *ensembling* after refusing to respond to
anything else — 0.408 solo, 0.432 blended. Different backbones apparently disagree about
different exclamations, and averaging their disagreement helps where no single-model
technique did.

---

## Other things about the data

**Diacritics (tashkeel)** appear inconsistently — some words carry them, most don't. Current
Arabic encoders were pretrained on undiacritised text, so they're noise at best. We strip
them from the model's input. Worth noting for a future attempt: diacritics may carry actual
pause information (a sukun at a pause point), and XLM-R can read them natively, so there's a
possible signal there we never tested.

**Style varies by document.** These are individual books with individual editors, and
punctuation density and habits differ noticeably between them. This is the strongest argument
for document-level or book-level validation splits rather than random 5-fold, and it's the
experiment I'd run first next time.

**The source is probably KSAA proofread books.** The AbjadNLP 2025 paper used 25 of them and
its per-class numbers line up with ours closely enough that it's likely the same family of
data. That paper's warning about severe domain shift across books is worth taking seriously.

"""Offline per-class model combination over saved run artifacts (zero GPU).

Level 1 — greedy blend: per class, search subsets/weights of model OOF probs; w=anchor-only
is always a candidate, so the blend can never score below the best single model on OOF.
Level 2 — GBDT stack: per class, HistGradientBoosting over [all model probs + neighbor-context
mean probs + lexical/positional flags], honestly cross-fitted by doc parity.
Per class the HONEST cross-fitted winner (blend vs stack) is used for the test submission.

Usage: python stack_ens.py v10 v11 v13 v14      (first tag = anchor)
"""
import sys, os, itertools, numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.ensemble import HistGradientBoostingClassifier

A = os.environ.get("ARTIFACT_DIR", "./artifacts_ens") + "/"
DATA_DIR = os.environ.get("DATA_DIR", "./muraqqamchallenge")
TEST_CSV = f"{DATA_DIR}/test.csv"
TRAIN_CSV = f"{DATA_DIR}/train.csv"
SYMBOLS = [".", "،", "؟", "!", ":", "؛", "-"]
SYM2COL = {s: i for i, s in enumerate(SYMBOLS)}
CANON_ORDER = "؟!-:؛،."
TERMINAL = [SYM2COL[s] for s in (".", "؟", "!")]
QUOTATIVE = {"قال","وقال","فقال","قالت","وقالت","قالوا","يقول","تقول",
             "أجاب","قائلا","قائلاً","فسأل","سأل","نادى","ينادي"}
HONORIFIC_NEXT = {"ﷺ", "رضي"}

MODELS = sys.argv[1:] or ["v10", "v11"]
ANCHOR = MODELS[0]
for v in MODELS:
    for f in ["oof_symprob", "gold_symmh", "test_symprob", "test_doc_offsets", "test_ids"]:
        p = f"{A}{f}_{v}.npy"
        if not os.path.exists(p):
            print(f"MISSING {p} -- run not finished / not pulled yet"); sys.exit(1)

oof = {v: np.load(f"{A}oof_symprob_{v}.npy").astype(np.float64) for v in MODELS}
test = {v: np.load(f"{A}test_symprob_{v}.npy").astype(np.float64) for v in MODELS}
gold = np.load(f"{A}gold_symmh_{ANCHOR}.npy").astype(np.int64)
for v in MODELS[1:]:
    assert np.array_equal(gold, np.load(f"{A}gold_symmh_{v}.npy").astype(np.int64)), \
        f"gold mismatch {v} -- different fold data?!"
off = np.load(f"{A}oof_doc_offsets_{ANCHOR}.npy")
toff = np.load(f"{A}test_doc_offsets_{ANCHOR}.npy")
tids = np.load(f"{A}test_ids_{ANCHOR}.npy")
ndoc = len(off) - 1
docid = np.concatenate([np.full(off[i+1]-off[i], i) for i in range(ndoc)])
even = (docid % 2 == 0)
print(f"aligned OK | OOF {gold.shape} | {ndoc} docs | models {MODELS}")

# ---------- exact 1-D threshold ----------
def best_thr(scores, y):
    order = np.argsort(-scores); ys = y[order]; ss = scores[order]
    tp = np.cumsum(ys); fp = np.cumsum(1-ys); fn = ys.sum()-tp
    f1 = 2*tp/np.maximum(2*tp+fp+fn, 1); k = int(np.argmax(f1))
    tau = (ss[k]+ss[k+1])/2 if k+1 < len(ss) else ss[k]-1e-9
    return float(tau), float(f1[k])

# ---------- Level 1: per-class blend candidates ----------
# candidates per class: every non-empty subset (equal weights) + anchor-vs-rest weight grid
# COARSE=1 hardened mode: per class only equal-weight top-k (ranked by solo honest F1)
# + anchor grid -- ~10 candidates instead of 2^M, less selection overfit at high M.
COARSE = os.environ.get("COARSE", "0") == "1"
def blend_candidates():
    cands = []
    idx = list(range(len(MODELS)))
    for r in range(1, len(MODELS)+1):
        for sub in itertools.combinations(idx, r):
            w = np.zeros(len(MODELS)); w[list(sub)] = 1.0/r
            cands.append(w)
    if len(MODELS) > 1:
        for wa in [0.5,0.6,0.7,0.8,0.9]:
            w = np.full(len(MODELS), (1-wa)/(len(MODELS)-1)); w[0] = wa
            cands.append(w)
    return cands
CANDS = blend_candidates()

def coarse_candidates(j, P_, gold_):
    solo = []
    for m in range(len(MODELS)):
        xs = []
        for fit, ev in [(even, ~even), (~even, even)]:
            tau, _ = best_thr(P_[m, fit, j], gold_[fit, j])
            xs.append(f1_score(gold_[ev, j], P_[m, ev, j] >= tau, zero_division=0))
        solo.append(np.mean(xs))
    rank = list(np.argsort(solo)[::-1])
    cands = []
    for k in range(1, len(MODELS)+1):          # equal weight of top-k per-class models
        w = np.zeros(len(MODELS)); w[rank[:k]] = 1.0/k
        cands.append(w)
    w = np.zeros(len(MODELS)); w[0] = 1.0      # anchor floor
    cands.append(w)
    for wa in [0.5, 0.75]:                     # anchor + equal rest, coarse grid
        w = np.full(len(MODELS), (1-wa)/(len(MODELS)-1)); w[0] = wa
        cands.append(w)
    return cands
P = np.stack([oof[v] for v in MODELS])       # (M, N, 7)
PT = np.stack([test[v] for v in MODELS])

def blend_col(w, j, mat):  # weighted probs for class j
    return np.tensordot(w, mat[:, :, j], axes=1)

BLEND_W = np.zeros((7, len(MODELS)))
for j in range(7):
    best = (-1, None)
    for w in (coarse_candidates(j, P, gold) if COARSE else CANDS):   # select by honest cross-fitted F1
        xs = []
        for fit, ev in [(even, ~even), (~even, even)]:
            p = blend_col(w, j, P)
            tau, _ = best_thr(p[fit], gold[fit, j])
            xs.append(f1_score(gold[ev, j], p[ev] >= tau, zero_division=0))
        m = float(np.mean(xs))
        if m > best[0] + 1e-6:
            best = (m, w)
    BLEND_W[j] = best[1]
blend_oof = np.stack([blend_col(BLEND_W[j], j, P) for j in range(7)], 1)
blend_test = np.stack([blend_col(BLEND_W[j], j, PT) for j in range(7)], 1)

# ---------- feature builders for the stack ----------
def build_words(df):
    return [str(t).split() for t in df["text"]]
train_words = build_words(pd.read_csv(TRAIN_CSV))
tdf = pd.read_csv(TEST_CSV)
test_words_by_id = {int(r.id): str(r.text).split() for r in tdf.itertuples()}
test_words = [test_words_by_id[int(i)] for i in tids]

def lexical_feats(words_list, offsets, mean_p):
    N = offsets[-1]
    F = np.zeros((N, 11), dtype=np.float32)
    for d, words in enumerate(words_list):
        s, e = offsets[d], offsets[d+1]
        n = e - s
        assert n == len(words), f"doc {d}: offsets {n} vs words {len(words)}"
        term = mean_p[s:e][:, TERMINAL].sum(1)
        dist, since = np.zeros(n), 0.0
        for i in range(n):
            dist[i] = since
            since = 0.0 if term[i] >= 0.5 else since + 1.0
        for i, w in enumerate(words):
            nxt = words[i+1] if i+1 < n else ""
            F[s+i] = [
                min(len(w), 20), float(any(c.isdigit() for c in w)),
                float(nxt in HONORIFIC_NEXT or w == "ﷺ"),
                float(w in QUOTATIVE), float(nxt.startswith("«") or nxt.startswith('"')),
                float(i == n-1), float(i == 0), i/max(n-1, 1),
                min(dist[i], 60)/60.0, np.log1p(n), min(n-1-i, 30)/30.0,
            ]
    return F

def neighbor_feats(mean_p, offsets):
    outs = []
    for shift in (-2, -1, 1, 2):
        sh = np.zeros_like(mean_p)
        for d in range(len(offsets)-1):
            s, e = offsets[d], offsets[d+1]
            blk = mean_p[s:e]
            if shift > 0:
                sh[s:e-shift] = blk[shift:]        # row i sees the word at i+shift
            else:
                sh[s-shift:e] = blk[:e-s+shift]    # row i sees the word at i+shift (shift<0)
        outs.append(sh)
    return np.hstack(outs)

def make_X(mat, offsets, words_list):
    mean_p = mat.mean(0)                                   # (N,7)
    per_model = np.hstack([mat[m] for m in range(mat.shape[0])])
    return np.hstack([per_model, mean_p,
                      neighbor_feats(mean_p, offsets),
                      lexical_feats(words_list, offsets, mean_p)]).astype(np.float32)

X = make_X(P, off, train_words)
XT = make_X(PT, toff, test_words)
print(f"stack features: X {X.shape} | XT {XT.shape}")

def gbdt():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, random_state=42)

# honest cross-fitted stack OOF probs (fit even -> predict odd, and vice versa)
stack_oof = np.zeros((len(gold), 7))
for j in range(7):
    for fit, ev in [(even, ~even), (~even, even)]:
        clf = gbdt().fit(X[fit], gold[fit, j])
        stack_oof[ev, j] = clf.predict_proba(X[ev])[:, 1]

# ---------- per-class honest comparison: blend vs stack ----------
def honest_f1(pcol, j):
    xs = []
    for fit, ev in [(even, ~even), (~even, even)]:
        tau, _ = best_thr(pcol[fit], gold[fit, j])
        xs.append(f1_score(gold[ev, j], pcol[ev] >= tau, zero_division=0))
    return float(np.mean(xs))

USE_STACK = np.zeros(7, bool)
print(f"\n{'mark':>4} {'blend':>8} {'stack':>8}  winner   blend-weights")
hb, hs = np.zeros(7), np.zeros(7)
for j in range(7):
    hb[j] = honest_f1(blend_oof[:, j], j)
    hs[j] = honest_f1(stack_oof[:, j], j)
    USE_STACK[j] = hs[j] > hb[j] + 0.002        # stack must beat blend by margin (it has more capacity to overfit)
    wdesc = {MODELS[m]: round(float(BLEND_W[j][m]), 2) for m in range(len(MODELS)) if BLEND_W[j][m] > 0}
    print(f"{SYMBOLS[j]:>4} {hb[j]:>8.4f} {hs[j]:>8.4f}  {'STACK' if USE_STACK[j] else 'blend':>6}   {wdesc}")
final_honest = float(np.mean([hs[j] if USE_STACK[j] else hb[j] for j in range(7)]))
print(f"\nHONEST cross-fitted macro: blend={hb.mean():.4f} stack={hs.mean():.4f} "
      f"per-class-winner={final_honest:.4f}")

# ---------- final: full-OOF thresholds; stack refit on all OOF for test ----------
stack_test = np.zeros((XT.shape[0], 7))
for j in range(7):
    if USE_STACK[j]:
        clf = gbdt().fit(X, gold[:, j])
        stack_test[:, j] = clf.predict_proba(XT)[:, 1]
final_oof = np.where(USE_STACK[None, :], stack_oof, blend_oof)
final_test = np.where(USE_STACK[None, :], stack_test, blend_test)
TAU = np.zeros(7)
for j in range(7):
    TAU[j], _ = best_thr(final_oof[:, j], gold[:, j])
pred = (final_oof >= TAU[None, :]).astype(int)
print("full-OOF tuned macro (optimistic):",
      round(float(np.mean([f1_score(gold[:, j], pred[:, j], zero_division=0) for j in range(7)])), 4))

# ---------- submission ----------
VALID = set(SYMBOLS)
def _tok(text):
    pairs, cur, inw = [], [], False
    for ch in str(text):
        if ch.isspace():
            if inw: pairs.append(["".join(cur), []]); cur = []; inw = False
            continue
        if ch in VALID:
            if inw: pairs.append(["".join(cur), [ch]]); cur = []; inw = False
            else:
                if pairs: pairs[-1][1].append(ch)
            continue
        if not inw: inw = True; cur = [ch]
        else: cur.append(ch)
    if inw: pairs.append(["".join(cur), []])
    return pairs
def check_align(raw, gen):
    rw = str(raw).strip().split()
    gw = [w for w, _ in _tok(gen)]
    assert len(gw) == len(rw), f"wc {len(rw)} vs {len(gw)}"

B = (final_test >= TAU[None, :]).astype(int)
rows = []
for i, tid in enumerate(tids):
    words = test_words[i]; sl = slice(toff[i], toff[i+1]); Bi = B[sl]
    txt = " ".join(w + "".join(c for c in CANON_ORDER if Bi[k, SYM2COL[c]] > 0)
                   for k, w in enumerate(words))
    check_align(" ".join(words), txt)
    rows.append({"id": int(tid), "final_text": txt})
sub = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
outp = "./submission_stack.csv"
sub.to_csv(outp, index=False)
print(f"wrote {outp} | {len(sub)} rows | models={MODELS} | stack-classes="
      f"{[SYMBOLS[j] for j in range(7) if USE_STACK[j]]}")

# ---------- teacher dump for pseudo-labeling (v17) ----------
np.save(f"{A}teacher_test_symprob.npy", final_test.astype(np.float32))
np.save(f"{A}teacher_taus.npy", TAU.astype(np.float32))
np.save(f"{A}teacher_test_doc_offsets.npy", toff)
np.save(f"{A}teacher_test_ids.npy", tids)
print(f"teacher dump: test probs {final_test.shape} + taus + offsets + ids -> {A}teacher_*.npy")

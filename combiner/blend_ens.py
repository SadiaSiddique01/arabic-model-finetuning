"""Offline greedy per-class blend of saved model artifacts (zero GPU).

Regression-proof: for each of the 7 marks, search a mix weight between the anchor (v10) and
each partner; w=1.0 (anchor only) is in the grid, so the blend can never score below the
anchor on OOF. Reports honest cross-fitted macro, then writes an ensemble submission.
"""
import sys, os, numpy as np, pandas as pd
from sklearn.metrics import f1_score

A = "./artifacts_ens/"
TEST_CSV = "./muraqqamchallenge/test.csv"
TRAIN_CSV = "./muraqqamchallenge/train.csv"
SYMBOLS = [".", "،", "؟", "!", ":", "؛", "-"]
SYM2COL = {s: i for i, s in enumerate(SYMBOLS)}
CANON_ORDER = "؟!-:؛،."
ANCHOR = "v10"
PARTNERS = [t for t in sys.argv[1:]] or ["v11"]     # e.g. python blend_ens.py v11
MODELS = [ANCHOR] + PARTNERS

def need(v):
    for f in ["oof_symprob", "gold_symmh", "test_symprob", "test_doc_offsets", "test_ids"]:
        p = f"{A}{f}_{v}.npy"
        if not os.path.exists(p):
            print(f"MISSING {p} -- run not finished / not pulled yet"); sys.exit(1)
for v in MODELS: need(v)

oof = {v: np.load(f"{A}oof_symprob_{v}.npy").astype(np.float64) for v in MODELS}
test = {v: np.load(f"{A}test_symprob_{v}.npy").astype(np.float64) for v in MODELS}
gold = np.load(f"{A}gold_symmh_{ANCHOR}.npy").astype(np.int64)
# alignment checks
for v in PARTNERS:
    g2 = np.load(f"{A}gold_symmh_{v}.npy").astype(np.int64)
    assert gold.shape == oof[v].shape, f"OOF shape mismatch {v}"
    assert np.array_equal(gold, g2), f"gold mismatch {v} -- different fold data?!"
print(f"aligned OK | OOF {gold.shape} | models {MODELS}")

# competition metric (verbatim)
from sklearn.preprocessing import MultiLabelBinarizer
VALID = set(SYMBOLS)
def _tok(text):
    pairs, cur, inw = [], [], False
    for ch in str(text):
        if ch.isspace():
            if inw: pairs.append(["".join(cur), []]); cur=[]; inw=False
            continue
        if ch in VALID:
            if inw: pairs.append(["".join(cur), [ch]]); cur=[]; inw=False
            else:
                if pairs: pairs[-1][1].append(ch)
            continue
        if not inw: inw=True; cur=[ch]
        else: cur.append(ch)
    if inw: pairs.append(["".join(cur), []])
    return pairs
def extract(raw, gen):
    rw = str(raw).strip().split(); pairs=_tok(gen); gw=[w for w,_ in pairs]
    assert len(gw)==len(rw), f"wc {len(rw)} vs {len(gw)}"
    return [[c for c in g if c in VALID] or ["0"] for _,g in pairs]
def comp_score(raws, golds, preds):
    T,P=[],[]
    for r,g,p in zip(raws,golds,preds):
        T.extend(extract(r,g)); P.extend(extract(r,p))
    mlb=MultiLabelBinarizer(classes=sorted(VALID)+["0"])
    yt=mlb.fit_transform(T); yp=mlb.transform(P); cl=list(mlb.classes_)
    cols=[i for i in range(len(cl)) if cl[i]!="0"]
    return float(f1_score(yt[:,cols],yp[:,cols],average="macro",zero_division=0))

def best_thr(scores, y):
    order=np.argsort(-scores); ys=y[order]; ss=scores[order]
    tp=np.cumsum(ys); fp=np.cumsum(1-ys); fn=ys.sum()-tp
    f1=2*tp/np.maximum(2*tp+fp+fn,1); k=int(np.argmax(f1))
    tau=(ss[k]+ss[k+1])/2 if k+1<len(ss) else ss[k]-1e-9
    return float(tau), float(f1[k])

WGRID=[0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]  # weight on ANCHOR
def blend_oof(mask, weights):
    """weighted OOF symbol probs given per-class anchor-weight (rest split evenly on partners)."""
    out=np.zeros_like(oof[ANCHOR])
    for j in range(7):
        wa=weights[j]; out[:,j]=wa*oof[ANCHOR][:,j]
        if PARTNERS:
            wp=(1-wa)/len(PARTNERS)
            for v in PARTNERS: out[:,j]+=wp*oof[v][:,j]
    return out

# per-class greedy weight on given fit-mask, thresholds from same mask
def fit_weights_thresholds(fit):
    W=np.ones(7); TAU=np.full(7,0.5)
    for j in range(7):
        best=(-1,1.0,0.5)
        yj=gold[fit,j]
        for wa in WGRID:
            p=wa*oof[ANCHOR][fit,j]
            if PARTNERS:
                wp=(1-wa)/len(PARTNERS)
                for v in PARTNERS: p=p+wp*oof[v][fit,j]
            tau,f=best_thr(p,yj)
            if f>best[0]+1e-6: best=(f,wa,tau)
        W[j]=best[1]; TAU[j]=best[2]
    return W,TAU

# ---- honest cross-fitted estimate (docs split by parity via offsets) ----
off=np.load(f"{A}oof_doc_offsets_{ANCHOR}.npy")
ndoc=len(off)-1
docid=np.concatenate([np.full(off[i+1]-off[i], i) for i in range(ndoc)])
even=(docid%2==0)
def macro_on(pred_bin, y): return float(np.mean([f1_score(y[:,j],pred_bin[:,j],zero_division=0) for j in range(7)]))
xf=[]
for fitm,evm in [(even,~even),(~even,even)]:
    W,TAU=fit_weights_thresholds(fitm)
    ob=blend_oof(None,W)
    pred=(ob[evm]>=TAU[None,:]).astype(int)
    xf.append(macro_on(pred,gold[evm]))
cvx=float(np.mean(xf))

# baselines (single-model full-OOF tuned macro)
def single_macro(v):
    m=[]
    for j in range(7):
        tau,f=best_thr(oof[v][:,j],gold[:,j]); m.append(f)
    return float(np.mean(m))
print("\n--- single-model full-OOF symbol macro ---")
for v in MODELS: print(f"  {v}: {single_macro(v):.4f}")

# final weights/thresholds on FULL OOF
W,TAU=fit_weights_thresholds(np.ones(len(gold),bool))
ob=blend_oof(None,W)
full_macro=macro_on((ob>=TAU[None,:]).astype(int),gold)
print("\n--- greedy per-class blend ---")
print("  anchor-weight per mark:", {SYMBOLS[j]:round(float(W[j]),2) for j in range(7)})
print("  thresholds          :", {SYMBOLS[j]:round(float(TAU[j]),3) for j in range(7)})
for j in range(7):
    pj=(ob[:,j]>=TAU[j]).astype(int)
    print(f"    {SYMBOLS[j]}: F1={f1_score(gold[:,j],pj,zero_division=0):.4f}  w_anchor={W[j]:.2f}")
print(f"\n  full-OOF blended macro   = {full_macro:.4f}")
print(f"  HONEST cross-fitted macro= {cvx:.4f}   (compare to anchor {single_macro(ANCHOR):.4f})")

# ---- build test submission from blended test probs ----
toff=np.load(f"{A}test_doc_offsets_{ANCHOR}.npy")
tids=np.load(f"{A}test_ids_{ANCHOR}.npy")
tdf=pd.read_csv(TEST_CSV); id2words={int(r.id):str(r.text).split() for r in tdf.itertuples()}
tb=np.zeros_like(test[ANCHOR])
for j in range(7):
    wa=W[j]; tb[:,j]=wa*test[ANCHOR][:,j]
    if PARTNERS:
        wp=(1-wa)/len(PARTNERS)
        for v in PARTNERS: tb[:,j]+=wp*test[v][:,j]
pred=(tb>=TAU[None,:]).astype(int)
rows=[]
for i,tid in enumerate(tids):
    words=id2words[int(tid)]; sl=slice(toff[i],toff[i+1]); B=pred[sl]
    assert len(words)==B.shape[0], f"word/prob mismatch doc {tid}"
    txt=" ".join(w+"".join(c for c in CANON_ORDER if B[k,SYM2COL[c]]>0) for k,w in enumerate(words))
    rows.append({"id":int(tid),"final_text":txt})
sub=pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
# alignment self-check
for r in sub.itertuples():
    extract(" ".join(id2words[int(r.id)]), r.final_text)
outp="./submission_ens.csv"
sub.to_csv(outp,index=False)
print(f"\nwrote {outp} | {len(sub)} rows | models={MODELS}")

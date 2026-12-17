#!/usr/bin/env python3
"""Paired comparison of a fine-tuned ERS arm against its base comparator (same regions, code, sampling):
correct per SAMPLED edit (per-task paired sign test), usable rate, CodeT-selected, oracle over own edits.
Usage: python3 -I scripts/paper/ft_compare.py BASE_RUN:ARM_RUN ..."""
import json,glob,os,sys,math,statistics as st
sys.path.insert(0,'scripts/paper'); import ers
def load(r): return {os.path.basename(p)[:-5]:json.load(open(p)) for p in glob.glob(f'runs/paper/grid/{r}/sel/*.json')}
def gen(r,i):
    p=f'runs/paper/grid/{r}/gen/{i}.json'; return json.load(open(p)) if os.path.exists(p) else {}
def sp(b,c):
    n=b+c;k=min(b,c);return min(1,2*sum(math.comb(n,i) for i in range(k+1))/2**n) if n else 1
def cmp(base,arm):
    B,A=load(base),load(arm); ids=sorted(set(B)&set(A))
    if len(ids)<100: print(arm,'only',len(ids),'tasks'); 
    ed=lambda s:[c for c in s['cands'] if c['label'].startswith('ers')]
    def rate(r,S,i):
        n=len(gen(r,i).get('edits_raw',[])); return sum(bool(c.get('resolved')) for c in ed(S[i]))/n if n else 0
    def use(r,S,i):
        n=len(gen(r,i).get('edits_raw',[])); return len(ed(S[i]))/n if n else 0
    pb=[rate(base,B,i) for i in ids]; pa=[rate(arm,A,i) for i in ids]
    up=sum(a>b for b,a in zip(pb,pa)); dn=sum(a<b for b,a in zip(pb,pa))
    pick=lambda s:next((c.get('resolved',False) for c in s['cands'] if c['label']==ers.choose(s,'codet')),False)
    cb=[pick(B[i]) for i in ids]; ca=[pick(A[i]) for i in ids]
    ob=sum(any(c.get('resolved') for c in ed(B[i])) for i in ids); oa=sum(any(c.get('resolved') for c in ed(A[i])) for i in ids)
    print(f"{arm} vs {base} (n={len(ids)}): correct/sampled {100*st.mean(pb):.1f}% -> {100*st.mean(pa):.1f}% (tasks better {up} worse {dn}, p={sp(min(up,dn),max(up,dn)):.3f}) | usable {100*st.mean(use(base,B,i) for i in ids):.0f}% -> {100*st.mean(use(arm,A,i) for i in ids):.0f}% | CodeT {sum(cb)} -> {sum(ca)} (only base {sum(x and not y for x,y in zip(cb,ca))}, only arm {sum(y and not x for x,y in zip(cb,ca))}) | oracle own {ob} -> {oa}")
for base,arm in [a.split(':') for a in sys.argv[1:]]: cmp(base,arm)

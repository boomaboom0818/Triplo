"""Fresh paired sensitivity checks: deeper stacks and mixed overbet ranges."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
from hashlib import blake2b
import json
from multiprocessing import get_context
import os
from pathlib import Path
import time

from poker.equity_policy import private_strength
from poker.fast_eval import CARD_ID
from poker.opponent_ranges import RangeProfileBook
from poker.large_open import LargeOpenTable
from scripts import v11_benchmark as b


class OverbetRegular:
    def __init__(self,inner,air_rate):self.inner,self.air_rate=inner,air_rate
    def __getattr__(self,name):return getattr(self.inner,name)
    def override(self,o,game):
        if not o.street or o.call or not game.can_raise():return None
        strong,top,pair=private_strength(tuple(CARD_ID[c] for c in o.hole),tuple(CARD_ID[c] for c in o.board))
        rate=.8 if strong else .55 if top else self.air_rate
        u=int.from_bytes(blake2b(repr(('overbet-stress',o.hole,o.board,o.history)).encode(),digest_size=8).digest(),'big')/(1<<64)
        if u>=rate:return None
        i=o.position;hi=game.stacks[i]+game.bets[i];lo=min(hi,max(game.raise_size,2)+max(game.bets))
        return min(hi,max(lo,max(game.bets)+2*o.pot))


def shard(job):
    style,depth,field,seed,n,path=job;path=Path(path)
    if path.exists():
        old=json.loads(path.read_text())
        assert old.get('policy_sha256')==b.CTX['policy_sha256'], 'Mismatched stress policy source'
        return str(path)
    base=b.make('v10');arm=b.make('size');fish=b.StickyFish(seed=7)
    regs={'v10':[(OverbetRegular(p,.02 if style=='value' else .15),m) for p,m in b.regs_for('v10')['v10']]}
    rows=[];start=time.monotonic()
    for k in range(n):
        s=seed+k;hero,tags,st=b.table_for(field,s,'v10')
        if depth=='deep':st=[1500 if t!='fish' else stack for t,stack in zip(tags,st)]
        p,tr,bad,_,_=b.play(base,regs,fish,s,hero,tags,st,b.CTX['measured'])
        q,tq,illegal,_,_=b.play(arm,regs,fish,s,hero,tags,st,b.CTX['measured'])
        rows.append({'seed':s,'v10':p,'size':q,'changed':tr!=tq,'illegal':bad+illegal})
    path.write_text(json.dumps({'style':style,'depth':depth,'field':field,'n':n,'rows':rows,'elapsed_s':time.monotonic()-start,'policy_sha256':b.CTX['policy_sha256']}))
    print(style,depth,field,seed,n,round(time.monotonic()-start,1),flush=True)
    return str(path)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('runs/experiment/stress-v2'))
    args=ap.parse_args()
    os.nice(15)
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    p=Path('runs/experiment');out=args.out;out.mkdir(parents=True,exist_ok=True)
    b.CTX={'saved':json.loads((p/'playable-v64.json').read_text())['policy'],
           'book':RangeProfileBook.load('artifacts/opponent-ranges/book-sim.json'),
           'newbook':None,'foldcounts':{},'table':LargeOpenTable.load('artifacts/large-open/table-train-001.json'),
           'measured':json.loads((p/'measured-profiles.json').read_text()),
           'policy_sha256':b.sha(Path('poker/v11_candidates.py'))}
    jobs=[]
    for si,style in enumerate(('value','balanced')):
        for di,depth in enumerate(('standard','deep')):
            for fi,field in enumerate(('fish3_reg2','fish2_reg3')):
                for offset in range(0,16384,1024):
                    seed=12_100_000_000+si*100_000_000+di*10_000_000+fi*1_000_000+offset
                    jobs.append((style,depth,field,seed,1024,str(out/f'{style}-{depth}-{field}-{offset:05d}.json')))
    (out/'protocol.json').write_text(json.dumps({'cases':8,'paired_deals_per_case':16384,'seed':12_100_000_000,'air_overbet_rates':{'value':.02,'balanced':.15},'deep_stack_bb':1500,'primary_policy_strength':.35,'purpose':'sensitivity only; not pooled with primary confirmation'},indent=2))
    with ProcessPoolExecutor(2,mp_context=get_context('fork')) as pool:paths=list(pool.map(shard,jobs))
    grouped={};illegal=0
    for path in paths:
        r=json.loads(Path(path).read_text());key=f'{r["style"]}/{r["depth"]}/{r["field"]}'
        grouped.setdefault(key,[]).extend(r['rows']);illegal+=sum(x['illegal'] for x in r['rows'])
    summary={'illegal':illegal,'pairs':sum(len(v) for v in grouped.values()),'cases':{k:{'delta':b.est([r['size']-r['v10'] for r in rows]),'changed':sum(r['changed'] for r in rows)} for k,rows in grouped.items()}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()

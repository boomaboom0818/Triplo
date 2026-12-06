"""Paired v11 research against exact v10 (v9 + pressure-price cap .35).

One deterministic baseline trajectory records a conservative superset of each
candidate's opportunities. Unaffected trajectories are copied exactly; affected
ones replay the entire hand with identical deck/opponent RNG seeds. Mandatory
full replays verify the shortcut. Public-only model fitting uses disjoint seeds.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
from multiprocessing import get_context
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from poker.fast_game import BIG_BLIND,FastGame
from poker.opponent_ranges import RangeObservations,fit_book,RangeProfileBook,ProfileRangeModel,attach
from poker.v11_candidates import CandidatePolicy,SizeAwareRangeModel,FoldExploit,pressure_features
from scripts.v9_fix_benchmark import build_v9,parse_arm,core_of,est,weighted,V9_LIVE_WEIGHTS,LIVE_WEIGHTS
from scripts.range_profile_benchmark import StickyFish,build_regs,lineup,legal_in_game,public_hand
from scripts.fish_field_benchmark import FIELDS,deal,REG_BB
from scripts.v6_field_benchmark import hero_act_v5fast

ARMS=('size','size_all','fourbet20','fourbet25','steal','refresh','multiway','thin','semibluff')
CTX={}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make(arm,shadow=False):
    book=CTX['newbook'] if arm=='refresh' else CTX['book']
    pol,model=build_v9(CTX['saved'],book,CTX['table'],parse_arm('pg0.35'))
    if arm in ('size','size_all'):
        model=SizeAwareRangeModel(model,.35,nonfish_only=arm=='size')
        attach(pol.fallback,model)
    if arm=='semibluff':pol.fallback.semi_bluff=True
    exploit=FoldExploit(CTX['foldcounts']) if arm=='steal' or shadow else None
    pol=CandidatePolicy(pol,fourbet_price=.25 if shadow or arm=='fourbet25' else .20 if arm=='fourbet20' else None,
                        exploit=exploit,multiway_cap=shadow or arm=='multiway',
                        thin_value=shadow or arm=='thin',shadow=shadow)
    return pol,model


def table_for(field,seed,regs):
    if regs=='styled':return lineup(field,seed)
    hero,other,st=deal(field,seed)
    tags=other[:hero]+['hero']+other[hero:]
    return hero,['v10' if t=='reg' else t for t in tags],st[:hero]+[REG_BB]+st[hero:]


def play(hero_pair,reg_pool,fish,seed,hero,tags,stacks,measured,detect=False,record=False,full=False):
    seats,models={hero:hero_pair[0]},{hero:hero_pair[1]};used=Counter()
    for i,t in enumerate(tags):
        if t in ('hero','fish'):continue
        seats[i],models[i]=reg_pool[t][used[t]];used[t]+=1
    for i,seat in seats.items():seat.rng.seed(f'fish-bench:{seed}:{i}')
    kind={i:'fish' if t=='fish' else 'reg' for i,t in enumerate(tags)}
    game=FastGame(seed,button=5,stacks=[s*BIG_BLIND for s in stacks],lean=sum(1<<i for i,t in enumerate(tags) if t!='fish'))
    trail=[];illegal=0;saw_river=False;hits=set();folded_payoff=None
    policy=hero_pair[0]
    before=policy.opportunities.copy()
    while game.live:
        o=game.observe();i=o.position;t=tags[i]
        if t=='fish':action=fish.act(o,game)
        else:
            seat=seats[i]
            action=seat.override(o,game) if hasattr(seat,'override') else None
            if action is None:
                seat.fallback.profiles={j:measured[kind[j]] for j in range(6) if j!=i}
                seat.fallback.fish_seats={j for j in range(6) if tags[j]=='fish'}
                ns={j:tags[j] for j in range(6) if j!=i}
                if models.get(i) is not None:
                    models[i].bind(ns)
                    if isinstance(models[i],SizeAwareRangeModel):models[i].fish_seats=set(seat.fallback.fish_seats)
                if isinstance(seat,CandidatePolicy) and seat.exploit is not None:seat.exploit.bind(ns)
                if t=='hero' and detect and o.street:
                    hits.add('refresh');hits.add('semibluff')
                    for j,a in enumerate(o.active):
                        if a and j!=i and pressure_features(o,j):
                            hits.add('size_all')
                            if j not in seat.fallback.fish_seats:hits.add('size')
                action,_=hero_act_v5fast(seat,game,o)
            if t=='hero':
                trail.append((o.street,action))
                illegal+=not legal_in_game(game,o,action)
                saw_river|=o.street==3
        game.history.append((o.player,o.position,o.street,action,o.pot,o.call))
        game.act(action,checked=False)
        if not record and not full and CTX.get('early_fold',False) and not game.active[hero]:
            # A folded seat can win no pot and makes no further contributions.
            # Its payoff is fixed even while other seats continue the hand.
            folded_payoff=-game.paid[hero]/BIG_BLIND
            break
    for k,v in (policy.opportunities-before).items():
        if v:hits.update(('fourbet20','fourbet25') if k=='fourbet' else (k,))
    payoff=folded_payoff if folded_payoff is not None else game.payoffs[hero]/BIG_BLIND
    return payoff,trail,illegal,hits,public_hand(game,tags,hero,seed,saw_river) if record else None


def compatible_sources(previous,current):
    if previous==current:return True
    differences={k for k in previous.keys()|current.keys() if previous.get(k)!=current.get(k)}
    proof=CTX.get('harness_equivalence') or {}
    key='scripts/v11_benchmark.py'
    return (differences=={key} and proof.get('identical') and proof.get('comparisons',0)>=1024
            and previous[key]==proof.get('old_harness_sha256') and current[key]==proof.get('new_harness_sha256'))


def regs_for(regs):
    if regs=='v10':return {'v10':[build_v9(CTX['saved'],CTX['book'],CTX['table'],parse_arm('pg0.35')) for _ in range(3)]}
    return {tag:[(p,None) for p in ps] for tag,ps in build_regs(CTX['saved']).items()}


def train(job):
    field,seed,n,regs=job
    pol=make('v10');rp=regs_for(regs);fish=StickyFish(seed=7);obs=RangeObservations();folds={}
    for k in range(n):
        s=seed+k;hero,tags,st=table_for(field,s,regs)
        _,_,bad,_,hand=play(pol,rp,fish,s,hero,tags,st,CTX['measured'],record=True)
        if bad:raise RuntimeError('illegal training action')
        obs.ingest(hand)
        first=next((i for i,a in enumerate(hand.actions) if a[1]==0 and a[2]=='raise'),None)
        if first is None:continue
        opener=hand.actions[first][0]
        for seat,street,kind,_ in hand.actions[first+1:]:
            if street or seat==opener:break
            if seat!=hero:
                v=folds.setdefault(tags[seat],[0,0]);v[0]+=1;v[1]+=kind=='fold'
            if kind=='raise':break
    return obs.players,folds


def merge_observations(parts):
    # RangeObservations stores additive counts plus public shown-hand lists.
    merged=RangeObservations();folds={}
    for players,ff in parts:
        for name,p in players.items():
            if name not in merged.players:merged.players[name]=p;continue
            target=merged.players[name]
            for k,v in p.items():
                if isinstance(v,int):target[k]+=v
                elif isinstance(v,list):target[k].extend(v)
                elif k=='sizes':
                    for b,n in v.items():target[k][b]+=n
                elif k=='lines':
                    for st,cs in v.items():
                        for label,n in cs.items():target[k][st][label]+=n
                else:raise TypeError(k)
        for name,vs in ff.items():
            v=folds.setdefault(name,[0,0]);v[0]+=vs[0];v[1]+=vs[1]
    return merged,folds


def shard(job):
    field,seed,n,regs,arms,path,verify=job
    path=Path(path)
    if path.exists():
        old=json.loads(path.read_text())
        if compatible_sources(old.get('sources',{}),CTX['sources']) and old.get('complete'):return str(path)
        raise RuntimeError('Refusing to reuse mismatched/incomplete shard '+str(path))
    base=make('v10',shadow=True);plain=make('v10');pols={a:make(a) for a in arms}
    rp=regs_for(regs);fish=StickyFish(seed=7);rows=[];checked=0;start=time.monotonic()
    for k in range(n):
        s=seed+k;hero,tags,st=table_for(field,s,regs)
        value,trail,bad,hits,_=play(base,rp,fish,s,hero,tags,st,CTX['measured'],detect=True)
        row={'seed':s,'v10':value,'illegal':bad,'changed':{},'played':{}}
        for arm,pair in pols.items():
            if arm in hits:
                pay,tr,illegal,_,_=play(pair,rp,fish,s,hero,tags,st,CTX['measured'])
                row[arm]=pay;row['changed'][arm]=tr!=trail;row['played'][arm]=True;row['illegal']+=illegal
            else:row[arm]=value;row['changed'][arm]=False;row['played'][arm]=False
        if k<verify:
            again,tr,illegal,_,_=play(plain,rp,fish,s,hero,tags,st,CTX['measured'],full=True)
            assert (again,tr)==(value,trail) and not illegal,'shadow differs from v10'
            for arm,pair in pols.items():
                full_pay,_,illegal,_,_=play(pair,rp,fish,s,hero,tags,st,CTX['measured'],full=True)
                assert full_pay==row[arm] and not illegal,'shortcut mismatch '+arm
            checked+=1
        rows.append(row)
    report=dict(field=field,regs=regs,seed=seed,n=n,rows=rows,sources=CTX['sources'],verified=checked,
                illegal=sum(r['illegal'] for r in rows),elapsed_s=time.monotonic()-start,complete=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(report));tmp.replace(path)
    print(f'{regs}/{field} seed={seed} n={n} seconds={report["elapsed_s"]:.1f}',flush=True)
    return str(path)


def summarize(paths,arms):
    buckets={};verified=illegal=0
    for path in paths:
        r=json.loads(Path(path).read_text());buckets.setdefault((r['regs'],r['field']),[]).extend(r['rows'])
        verified+=r['verified'];illegal+=r['illegal']
    out={'verified_deals':verified,'illegal':illegal,'fields':{},'weighted':{}}
    for (regs,field),rows in buckets.items():
        assert len({r['seed'] for r in rows})==len(rows)
        out['fields'].setdefault(regs,{})[field]={'n':len(rows),'v10':est([r['v10'] for r in rows]),'arms':{a:dict(delta=est([r[a]-r['v10'] for r in rows]),changed=sum(r['changed'][a] for r in rows),capped=est([max(-50,min(50,r[a]))-max(-50,min(50,r['v10'])) for r in rows])) for a in arms}}
    for regs,fields in out['fields'].items():
        out['weighted'][regs]={a:{'v9_mix':weighted({f:v['arms'][a]['delta'] for f,v in fields.items()},V9_LIVE_WEIGHTS),'historical_mix':weighted({f:v['arms'][a]['delta'] for f,v in fields.items()},LIVE_WEIGHTS)} for a in arms}
    return out


def main():
    global CTX
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=('train','screen','confirm'),required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--inputs',type=Path,default=ROOT/'runs/experiment')
    ap.add_argument('--deals',type=int,default=4096,help='per field per regular population')
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--shard-size',type=int,default=1024)
    ap.add_argument('--verify',type=int,default=8)
    ap.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    ap.add_argument('--regs',nargs='+',choices=('v10','styled'),default=['v10','styled'])
    args=ap.parse_args()
    if not 1<=args.workers<=8:ap.error('Use 1–8 workers to preserve live client capacity')
    os.nice(15)
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    from poker.large_open import LargeOpenTable
    args.out.mkdir(parents=True,exist_ok=True)
    CTX={'saved':json.loads((args.inputs/'playable-v64.json').read_text())['policy'],
         'measured':json.loads((args.inputs/'measured-profiles.json').read_text()),
         'book':RangeProfileBook.load(ROOT/'artifacts/opponent-ranges/book-sim.json'),
         'table':LargeOpenTable.load(ROOT/'artifacts/large-open/table-train-001.json'),
         'foldcounts':{},'newbook':None,'early_fold':args.mode!='train'}
    proof_path=args.inputs/'early-fold-equivalence.json'
    CTX['harness_equivalence']=json.loads(proof_path.read_text()) if proof_path.exists() else None
    paths=[*sorted((ROOT/'poker').glob('*.py')),Path(__file__),*[ROOT/'scripts'/s for s in ('v9_fix_benchmark.py','v6_field_benchmark.py','fish_field_benchmark.py','range_profile_benchmark.py')],args.inputs/'playable-v64.json',args.inputs/'measured-profiles.json',ROOT/'artifacts/opponent-ranges/book-sim.json',ROOT/'artifacts/large-open/table-train-001.json']
    CTX['sources']={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):sha(p) for p in paths}
    if args.mode!='train':
        CTX['foldcounts']=json.loads((args.inputs/'foldcounts.json').read_text())
        CTX['newbook']=RangeProfileBook.load(args.inputs/'refreshed-sim-book.json')
        CTX['sources']['refreshed-sim-book']=sha(args.inputs/'refreshed-sim-book.json')
        CTX['sources']['foldcounts']=sha(args.inputs/'foldcounts.json')
    (args.out/'protocol.json').write_text(json.dumps(dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},sources=CTX['sources'],harness_equivalence=CTX['harness_equivalence']),indent=2))
    jobs=[]
    for ri,regs in enumerate(args.regs):
        for fi,field in enumerate(FIELDS):
            for offset in range(0,args.deals,args.shard_size):
                seed=args.seed+ri*100_000_000+fi*10_000_000+offset;n=min(args.shard_size,args.deals-offset)
                jobs.append((field,seed,n,regs) if args.mode=='train' else (field,seed,n,regs,args.arms,str(args.out/f'{regs}-{field}-{offset:07d}.json'),args.verify))
    with ProcessPoolExecutor(args.workers,mp_context=get_context('fork')) as pool:
        if args.mode=='train':
            obs,folds=merge_observations(pool.map(train,jobs))
            book=fit_book(obs,CTX['book'].shrink,meta={'train_seed':args.seed,'deals':args.deals,'regs':args.regs,'public_only':True})
            book.save(args.inputs/'refreshed-sim-book.json')
            (args.inputs/'foldcounts.json').write_text(json.dumps(folds,indent=2))
            (args.inputs/'training-observations.json').write_text(json.dumps(obs.players))
            print(json.dumps({'profiles':len(book.profiles),'foldcounts':folds}),flush=True)
        else:
            paths=list(pool.map(shard,jobs));summary=summarize(paths,args.arms)
            (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
            print(json.dumps({k:v for k,v in summary.items() if k!='fields'},indent=2),flush=True)


if __name__=='__main__':main()

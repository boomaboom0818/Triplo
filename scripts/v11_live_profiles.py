"""Chronological public-only range-book refresh and held-out scoring.

Does not write the live book. Exposed cards score predictions only after each
holding distribution was formed from a decision-time Observation.
"""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from math import log,sqrt
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from poker.game import Observation
from poker.fast_eval import CARD_ID
from poker.opponent_ranges import RangeObservations,RangeProfileBook,fit_book,ProfileRangeModel,file_sha256
from poker.opponent_range_logs import read_session


def names(d):
    s=d.get('snapshot')
    if not s:return {}
    ss=sorted([x for x in s['seats'] if x.get('in_hand')],key=lambda x:x['seat'])
    dealer=s['dealer_seat'];ss=[x for x in ss if x['seat']>dealer]+[x for x in ss if x['seat']<=dealer]
    pad=6-len(ss)
    return {i+pad if i>=2 else i:x['name'] for i,x in enumerate(ss) if not x['folded'] and x['seat']!=d['seat']}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--holdout-from',default='2026-12-05T00:00:00-08:00')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    cutoff=datetime.fromisoformat(args.holdout_from).timestamp()
    oldpath=args.project/'runs/deployments/triplo-v9-20261130/live-ranges.json'
    old=RangeProfileBook.load(oldpath);obs=RangeObservations();sources={};heldout_ids=set()
    for session in sorted((args.project/'runs/deployments').glob('*/*/session.jsonl')):
        trace=session.with_name('trace.jsonl')
        if not trace.exists():continue
        public,_=read_session(session,trace)
        sources[str(session)]=file_sha256(session)
        for hand in public:
            if hand.time<cutoff:obs.ingest(hand)
            else:heldout_ids.add(hand.hand_id)
    book=fit_book(obs,old.shrink,meta={'fit':'public-only chronological refresh; frozen shrinkage',
                                    'holdout_from':args.holdout_from,'train_hands':len(obs.seen),
                                    'source_session_hashes':sources})
    book.save(args.out/'candidate-live-ranges.json')
    hs=json.loads((args.project/'runs/analysis/v10-20261205/hands.json').read_text())
    models=[ProfileRangeModel(b.profile_for,b.shrink) for b in (old,book)]
    scores=[];examples=[];new_names=set();n=0
    for h in hs:
        if h['time']<cutoff or not h['decisions']:continue
        assert h['id'] not in obs.seen
        ds=[d for d in h['decisions'] if d['street']>0]
        if not ds:continue
        d=ds[-1];o=dict(d['observation'])
        for k in ('hole','board','stacks','active','legal'):o[k]=tuple(o[k])
        o['history']=tuple(tuple(x) for x in o['history']);o=Observation(**o)
        ns=names(d);board=tuple(CARD_ID[c] for c in o.board);known=tuple(sorted(CARD_ID[c] for c in o.hole+o.board))
        for m in models:m.bind(ns)
        deltas=[]
        # Physical seat -> padded policy position, via the exact decision snapshot.
        snap=d['snapshot'];ss=sorted([s for s in snap['seats'] if s.get('in_hand')],key=lambda s:s['seat'])
        dealer=snap['dealer_seat'];ss=[s for s in ss if s['seat']>dealer]+[s for s in ss if s['seat']<=dealer];pad=6-len(ss)
        positions={s['seat']:i+pad if i>=2 else i for i,s in enumerate(ss)}
        for seat,cards in h['result'].get('shown_cards',{}).items():
            pos=positions.get(int(seat))
            if pos not in ns or not o.active[pos]:continue
            combo=tuple(sorted(CARD_ID[c] for c in cards));probs=[]
            for m in models:
                pairs,cumulative,total=m.ranges(o,known,board,[pos])[0]
                idx=pairs.index(combo);mass=cumulative[idx]-(cumulative[idx-1] if idx else 0.)
                probs.append(max(1e-300,mass/total))
            delta=log(probs[1])-log(probs[0]);deltas.append(delta);n+=1
            if old.profile_for(ns[pos]) is None:new_names.add(ns[pos])
            if len(examples)<8:examples.append({'hand':h['id'],'opponent':ns[pos],'old_probability':probs[0],'new_probability':probs[1]})
        if deltas:scores.append(sum(deltas)/len(deltas))
    mean=sum(scores)/len(scores);se=sqrt(sum((x-mean)**2 for x in scores)/max(1,len(scores)-1)/len(scores))
    report={'train_hands':len(obs.seen),'old_profiles':len(old.profiles),'candidate_profiles':len(book.profiles),
            'holdout_from':args.holdout_from,'holdout_scored_hands':len(scores),'holdout_scored_opponents':n,
            'mean_log_probability_gain_per_hand':mean,'ci95':[mean-1.96*se,mean+1.96*se],
            'newly_covered_holdout_names':sorted(new_names),'examples':examples,
            'limits':'Showdown-selected holdings only. Predictive score is not a chip-profit estimate or permission to promote a new live book.',
            'candidate_sha256':file_sha256(args.out/'candidate-live-ranges.json')}
    (args.out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
